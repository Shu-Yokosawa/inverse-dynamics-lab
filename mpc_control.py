"""Supervise receding-horizon commands before applying them in simulation."""

import numpy as np

import mit_control
from mpc_qp import SolveError


class TrialStop(RuntimeError):
    """No command is applied on or after the third consecutive failure."""


class Controller:
    """Use a monotonic ns clock for deadline enforcement, or None for offline scoring."""

    def __init__(self, planner, reference, dt, effort, *, clock=None):
        self.planner = planner
        self.effort = mit_control._vector("effort", effort).copy()
        if (self.effort <= 0).any():
            raise ValueError("expected positive effort limits")
        self.fallback = mit_control.controller(reference, dt, self.effort)
        self.clock = clock
        self.deadline_ns = round(dt * 1e9)
        self.step = 0
        self.previous = None
        self.consecutive = 0
        self.events = []

    def __call__(self, q, dq, target, target_velocity):
        if self.consecutive >= 3:
            raise TrialStop("MPC stopped")
        if self.clock is not None:
            start = self.clock()
        q = mit_control._vector("q", q)
        dq = mit_control._vector("dq", dq)
        reason = None
        try:
            u = np.asarray(self.planner.solve(self.step, q, dq, self.previous))
        except (SolveError, np.linalg.LinAlgError, FloatingPointError):
            reason = "solve_error"
        else:
            if (u.shape != (7,) or u.dtype.kind not in "iuf" or not np.isfinite(u).all()
                    or (np.abs(u) > self.effort).any()):
                reason = "invalid"
        if self.clock is not None and self.clock() - start > self.deadline_ns and reason is None:
            reason = "deadline"
        if reason:
            self.events.append((self.step, reason))
            self.consecutive += 1
            if self.consecutive >= 3:
                raise TrialStop(f"three MPC failures at step {self.step}")
            requested, applied = self.fallback(q, dq, target, target_velocity)
        else:
            self.consecutive = 0
            requested = applied = u
        self.previous = applied.copy()
        self.step += 1
        return requested, applied
