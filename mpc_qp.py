"""Five-step constrained tracking MPC for the fixed-base G1 right arm."""

import numpy as np
import pinocchio as pin
from scipy.optimize import LinearConstraint, minimize


HORIZON = 5
_NX, _NU = 14, 7
_N = HORIZON * _NU
_WEIGHTS = np.tile(np.repeat([1e4, 1.0], _NU), HORIZON)
_INPUT, _CHANGE = 2e-5, 5e-6
_DIFF = np.eye(_N) - np.eye(_N, k=-_NU)
_TOL = 1e-8


class SolveError(RuntimeError):
    """The planner could not return a feasible horizon."""


def _box_solution(hessian, rhs, optimum, limits):
    """Try a torque-only active set. Accept only with correct KKT multiplier signs."""
    active = np.abs(optimum) > limits
    trial = optimum.copy()
    for _ in range(8):
        free = ~active
        trial[active] = np.copysign(limits[active], trial[active])
        sub_rhs = rhs[free] - hessian[free][:, active] @ trial[active]
        trial[free] = np.linalg.solve(hessian[free][:, free], sub_rhs)
        violated = free & (np.abs(trial) > limits)
        release = active & (np.sign(trial) * (hessian @ trial - rhs) > 1e-10)
        if not (violated.any() or release.any()):
            return trial
        active = (active & ~release) | violated
    return None  # General constrained solve handles a cycling working set.


def _array(value, shape):
    arr = np.asarray(value)
    if arr.shape != shape or arr.dtype.kind not in "iuf" or not np.isfinite(arr).all():
        raise ValueError(f"expected finite real array of shape {shape}")
    return arr.astype(float, copy=False)


def _constrained(hessian, optimum, states, gain, lower, upper):
    # Cholesky whitening centers the objective on the unconstrained minimizer.
    # The resulting cost is 0.5 * ||z||² for U = optimum + transform @ z.
    transform = np.linalg.solve(np.linalg.cholesky(hessian).T, np.eye(_N))
    matrix = np.vstack((transform, gain @ transform))
    base = np.concatenate((optimum, states))
    scale = np.linalg.norm(matrix, axis=1)
    lo, hi = (lower - base) / scale, (upper - base) / scale
    # Keep the required correction near unity even for large state errors.
    units = max(1.0, lo.max(), -hi.min())
    constraint = LinearConstraint(matrix / scale[:, None], lo / units, hi / units)
    result = minimize(lambda z: 0.5 * (z @ z), np.zeros(_N), jac=lambda z: z,
                      constraints=constraint, method="SLSQP",
                      options={"maxiter": 20, "ftol": 1e-11})
    if not result.success:
        raise SolveError(f"constrained QP: {result.message}")
    return optimum + units * (transform @ result.x)


class Planner:
    def __init__(self, urdf, dt, effort, q_ref, dq_ref, ddq_ref):
        if not np.isscalar(dt) or not np.isfinite(dt) or dt <= 0:
            raise ValueError("expected positive timestep")
        model = pin.buildModelFromXML(urdf.decode())
        if model.nq != _NU or model.nv != _NU or model.names[4] != "right_elbow_joint":
            raise ValueError("expected a fixed-base G1 right arm")
        self.steps = len(q_ref)
        if self.steps == 0:
            raise ValueError("empty reference")
        q, v, a = (_array(x, (self.steps, _NU)) for x in (q_ref, dq_ref, ddq_ref))
        effort = np.minimum(_array(effort, (_NU,)), model.effortLimit)
        if np.any(effort <= 0):
            raise ValueError("expected positive effort limits")
        self.limit = np.tile(effort, HORIZON)
        lo = np.concatenate((model.lowerPositionLimit, -model.velocityLimit))
        hi = np.concatenate((model.upperPositionLimit, model.velocityLimit))
        self.lower = np.concatenate((-self.limit, np.tile(lo, HORIZON)))
        self.upper = np.concatenate((self.limit, np.tile(hi, HORIZON)))

        # Pad a closed trajectory with its initial stationary pose.
        self.x = np.vstack((np.hstack((q, v)), np.tile(np.r_[q[0], np.zeros(_NU)], (HORIZON, 1))))
        accelerations = np.vstack((a, np.zeros((HORIZON - 1, _NU))))
        n = len(accelerations)
        self.u = np.empty((n, _NU))
        self.A = np.empty((n, _NX, _NX))
        self.B = np.empty((n, _NX, _NU))
        self.defect = np.empty((n, _NX))
        data = model.createData()
        eye = np.eye(_NX)
        for i, acc in enumerate(accelerations):
            pos, vel = self.x[i, :_NU], self.x[i, _NU:]
            self.u[i] = pin.rnea(model, data, pos, vel, acc)
            fq, fv, fu = pin.computeABADerivatives(model, data, pos, vel, self.u[i])
            # Semi-implicit Euler: v+ = v + dt*a, q+ = q + dt*v+.
            self.A[i, _NU:] = eye[_NU:] + dt * np.hstack((fq, fv))
            self.A[i, :_NU] = eye[:_NU] + dt * self.A[i, _NU:]
            self.B[i, _NU:] = dt * fu
            self.B[i, :_NU] = dt * self.B[i, _NU:]
            v_next = vel + dt * acc
            self.defect[i] = np.concatenate((pos + dt * v_next, v_next)) - self.x[i + 1]

    def _prediction(self, step, state):
        """Condense the five linearized steps to X = offset + gain @ U."""
        offset = np.empty((HORIZON, _NX))
        gain = np.empty((HORIZON, _NX, _N))
        error = state - self.x[step]
        jac = np.zeros((_NX, _N))
        for k in range(HORIZON):
            i = step + k
            error = self.A[i] @ error + self.defect[i] - self.B[i] @ self.u[i]
            jac = self.A[i] @ jac
            jac[:, k * _NU:(k + 1) * _NU] = self.B[i]
            offset[k] = self.x[i + 1] + error
            gain[k] = jac
        return offset.ravel(), gain.reshape(-1, _N)

    def solve(self, step, q, dq, previous):
        if not isinstance(step, (int, np.integer)) or not 0 <= step < self.steps:
            raise ValueError("step outside reference")
        state = np.concatenate((_array(q, (_NU,)), _array(dq, (_NU,))))
        offset, gain = self._prediction(step, state)
        target = self.x[step + 1:step + HORIZON + 1].ravel()
        feedforward = self.u[step:step + HORIZON].ravel()
        # Penalize tracking error, deviation from nominal torque and torque changes.
        diff = _DIFF[_NU:] if previous is None else _DIFF
        weighted = gain.T * _WEIGHTS
        hessian = weighted @ gain + _CHANGE * (diff.T @ diff)
        hessian.flat[::_N + 1] += _INPUT
        rhs = weighted @ (target - offset) + _INPUT * feedforward
        if previous is not None:
            rhs[:_NU] += _CHANGE * _array(previous, (_NU,))
        try:
            optimum = np.linalg.solve(hessian, rhs)
            plan = optimum
            if np.any(np.abs(optimum) > self.limit):
                plan = _box_solution(hessian, rhs, optimum, self.limit)
            if plan is None or not self._feasible_states(offset + gain @ plan):
                plan = _constrained(hessian, optimum, offset + gain @ optimum,
                                    gain, self.lower, self.upper)
        except np.linalg.LinAlgError as exc:
            raise SolveError("singular condensed QP") from exc
        if not np.isfinite(plan).all() or np.any(np.abs(plan) > self.limit + _TOL):
            raise SolveError("invalid torque plan")
        # Remove only solver roundoff, then check every predicted state again.
        plan = np.clip(plan, -self.limit, self.limit)
        if not self._feasible_states(offset + gain @ plan):
            raise SolveError("invalid state plan")
        return plan[:_NU].copy()

    def _feasible_states(self, states):
        return (np.all(states >= self.lower[_N:] - _TOL)
                and np.all(states <= self.upper[_N:] + _TOL))
