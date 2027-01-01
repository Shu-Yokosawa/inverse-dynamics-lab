"""Target-trajectory inverse dynamics plus joint-space PD feedback."""

import mujoco as mj
import numpy as np

import mit_control
from pid_trial import KD, KP


def controller(reference, dt_s, effort, ddq_ref):
    """Consume one analytic target acceleration for each successful command."""
    if not isinstance(reference, mj.MjModel) or not (
            reference.nq == reference.nv == reference.njnt == 7):
        raise ValueError("expected a fixed-base seven-axis reference")
    if type(dt_s) not in (int, float) or not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("expected a positive timestep")
    limits = mit_control._vector("effort", effort).copy()
    if np.any(limits <= 0):
        raise ValueError("effort limits must be positive")
    accelerations = np.asarray(ddq_ref)
    if (accelerations.ndim != 2 or accelerations.shape[1] != 7 or not len(accelerations)
            or accelerations.dtype.kind not in "iuf"):
        raise ValueError("expected a nonempty N x 7 target acceleration sequence")
    accelerations = accelerations.astype(float, copy=True)
    if not np.isfinite(accelerations).all():
        raise ValueError("nonfinite target acceleration")
    target_data = mj.MjData(reference)
    step = 0

    def command(q, dq, target, target_velocity):
        nonlocal step
        if step >= len(accelerations):
            raise ValueError("target acceleration sequence exhausted")
        target_data.qpos[:] = mit_control._vector("target", target)
        target_data.qvel[:] = mit_control._vector("target_velocity", target_velocity)
        target_data.qacc[:] = accelerations[step]
        mj.mj_inverse(reference, target_data)
        if target_data.nefc or target_data.ncon or target_data.warning.number.any():
            raise ValueError(f"constraint or MuJoCo warning at target step {step}")
        # Inverse dynamics already includes gravity. Only PD uses measured state.
        cmd = mit_control.MitCommand(target, target_velocity, KP, KD, target_data.qfrc_inverse)
        torque = cmd.torque(q, dq, limits)
        step += 1
        return torque

    return command
