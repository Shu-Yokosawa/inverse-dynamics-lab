"""Cross-check pre-step M1 observations and the torque conventions used in replay."""

import mujoco as mj
import numpy as np
import pinocchio as pin

from excitation import ELBOW
from m1_data import DT, STEPS


WINDOW = round(0.5 / DT)
ATOL = 1e-8


def _maximum(values):
    result = float(np.max(np.abs(values)))
    if not np.isfinite(result):
        raise ValueError("nonfinite replay residual")
    return result


def check_inputs(urdf: bytes, drag: float, obs: dict) -> dict:
    """Report componentwise maximum absolute errors and three negative controls."""
    if (not isinstance(drag, (int, float, np.floating)) or isinstance(drag, bool)
            or not np.isfinite(drag) or drag < 0):
        raise ValueError("invalid elbow viscosity")
    if not isinstance(obs, dict) or set(obs) != {"time", "q", "dq", "ddq", "tau"}:
        raise ValueError("expected M1 observation fields")
    for name, values in obs.items():
        shape = (STEPS,) if name == "time" else (STEPS, 7)
        if (not isinstance(values, np.ndarray) or values.shape != shape
                or values.dtype != np.float64 or not np.isfinite(values).all()):
            raise ValueError(f"invalid {name} samples")
    q, dq, ddq, tau = (obs[k] for k in ("q", "dq", "ddq", "tau"))
    # Semi-implicit Euler advances positions with the updated velocity.
    errors = {
        "time_s": _maximum(obs["time"] - np.arange(STEPS) * DT),
        "initial_dq_rad_s": _maximum(dq[0]),
        "euler_q_rad": _maximum(np.diff(q, axis=0) - DT * dq[1:]),
        "euler_dq_rad_s": _maximum(np.diff(dq, axis=0) - DT * ddq[:-1]),
        "euler_ddq_rad_s2": _maximum(np.diff(q, n=2, axis=0) / DT**2 - ddq[1:-1]),
    }

    model = mj.MjModel.from_xml_string(urdf.decode())
    robot = pin.buildModelFromXML(urdf.decode())
    names = [model.joint(i).name for i in range(model.njnt)]
    if (not (model.nq == model.nv == robot.nq == robot.nv == len(names) == 7)
            or names != list(robot.names)[1:] or names[ELBOW] != "right_elbow_joint"):
        raise ValueError("inconsistent G1 joint order")
    if (np.any(q < robot.lowerPositionLimit) or np.any(q > robot.upperPositionLimit)
            or np.any(np.abs(dq) > robot.velocityLimit) or np.any(np.abs(tau) > robot.effortLimit)):
        raise ValueError("observations exceed joint limits")

    pdata = robot.createData()
    rigid = np.empty_like(tau)
    for i in range(STEPS):
        rigid[i] = pin.rnea(robot, pdata, q[i], dq[i], ddq[i])
    friction = np.zeros_like(tau)
    friction[:, ELBOW] = drag * dq[:, ELBOW]
    errors["inverse_Nm"] = _maximum(rigid + friction - tau)

    model.opt.timestep = DT
    model.opt.integrator = mj.mjtIntegrator.mjINT_EULER
    data = mj.MjData(model)
    for i in range(0, STEPS, WINDOW):
        mj.mj_resetData(model, data)
        data.time = obs["time"][i]
        data.qpos[:] = q[i]
        data.qvel[:] = dq[i]
        data.qfrc_applied[:] = tau[i] - friction[i]
        mj.mj_step(model, data)
        if data.nefc or data.ncon or data.warning.number.any():
            raise ValueError(f"invalid MuJoCo replay at sample {i}")
        for key, residual in (
            ("step_q_rad", data.qpos - q[i + 1]),
            ("step_dq_rad_s", data.qvel - dq[i + 1]),
            ("step_ddq_rad_s2", data.qacc - ddq[i]),
        ):
            errors[key] = max(errors.get(key, 0.0), _maximum(residual))

    for key, value in errors.items():
        if value > ATOL:
            raise ValueError(f"{key} residual {value} exceeds {ATOL}")
    return {
        **errors,
        "reversed_drag_Nm": _maximum(rigid - friction - tau),
        "no_drag_Nm": _maximum(rigid - tau),
        "reversed_drive_Nm": _maximum(rigid + friction + tau),
    }
