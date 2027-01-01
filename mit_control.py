"""Joint-side MIT commands with optional reference-model gravity compensation."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np

from pid_trial import KD, KP


def _vector(name, values):
    array = np.asarray(values)
    if array.shape != (7,) or array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a seven-axis numeric vector")
    array = array.astype(float, copy=False)
    if not np.isfinite(array).all():
        raise ValueError(f"nonfinite {name}")
    return array


@dataclass(frozen=True)
class MitCommand:
    q_ref: np.ndarray
    dq_ref: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    tau_ff: np.ndarray

    def __post_init__(self):
        for field in ("q_ref", "dq_ref", "kp", "kd", "tau_ff"):
            value = _vector(field, getattr(self, field)).copy()
            if field in ("kp", "kd") and np.any(value < 0):
                raise ValueError(f"{field} must be nonnegative")
            value.flags.writeable = False
            object.__setattr__(self, field, value)

    def torque(self, q, dq, effort):
        """Return requested and saturated torque in N·m, clipping only the total."""
        q, dq = _vector("q", q), _vector("dq", dq)
        limit = _vector("effort", effort)
        if np.any(limit <= 0):
            raise ValueError("effort limits must be positive")
        with np.errstate(over="ignore", invalid="ignore"):
            requested = self.kp * (self.q_ref - q) + self.kd * (self.dq_ref - dq) + self.tau_ff
        if not np.isfinite(requested).all():
            raise ValueError("nonfinite requested torque")
        return requested, np.clip(requested, -limit, limit)


def controller(reference, dt_s, effort):
    """Return a stateless PD law with the same call signature as the PID controller."""
    if type(dt_s) not in (int, float) or not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("expected a positive timestep")
    if reference is not None:
        if not (reference.nq == reference.nv == reference.njnt == 7):
            raise ValueError("expected a fixed-base seven-axis reference")
        gravity = mj.MjData(reference)

    def command(q, dq, target, target_velocity):
        tau_ff = np.zeros(7)
        if reference is not None:
            # Only q is copied. The separate, unintegrated data keeps dq at zero.
            gravity.qpos[:] = _vector("q", q)
            mj.mj_step1(reference, gravity)
            if gravity.warning.number.any():
                raise ValueError("MuJoCo warning in reference gravity calculation")
            tau_ff = gravity.qfrc_bias
        return MitCommand(target, target_velocity, KP, KD, tau_ff).torque(q, dq, effort)

    return command
