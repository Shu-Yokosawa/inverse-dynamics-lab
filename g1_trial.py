"""Headless, non-contact trial for the fixed-base G1 right arm."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


def simulate(urdf: bytes, config: dict) -> dict[str, np.ndarray]:
    """Record the state, applied torque and resulting acceleration at each step start."""
    model = mj.MjModel.from_xml_string(urdf.decode())
    names = [model.joint(i).name for i in range(model.njnt)]
    if not (model.nq == model.nv == model.njnt == 7 and names == config["joint_names"]):
        raise ValueError("expected seven fixed-base coordinates in configured joint order")
    if not model.jnt_limited.all() or np.any(model.jnt_type != mj.mjtJoint.mjJNT_HINGE):
        raise ValueError("expected limited revolute joints")

    # MuJoCo does not enforce URDF effort or velocity limits for qfrc_applied.
    root = ET.fromstring(urdf)
    limits = [root.find(f"joint[@name='{name}']/limit") for name in names]
    velocity = np.array([float(limit.get("velocity", "nan")) for limit in limits])
    effort = np.array([float(limit.get("effort", "nan")) for limit in limits])
    lower, upper = model.jnt_range.T
    if (not np.isfinite([lower, upper, velocity, effort]).all() or np.any(lower >= upper)
            or np.any(velocity <= 0) or np.any(effort <= 0)):
        raise ValueError("invalid joint limits")

    model.opt.integrator = mj.mjtIntegrator.mjINT_EULER
    model.opt.timestep = config["dt_s"]
    data = mj.MjData(model)
    data.qpos[:] = config["q0"]
    phases = np.random.default_rng(config["seed"]).uniform(0, 2 * np.pi, 7)
    steps = config["steps"]
    time = np.empty(steps)
    q, dq, ddq, tau = np.empty((4, steps, 7))

    def check_state(step):
        if not np.isfinite([data.qpos, data.qvel]).all():
            raise ValueError(f"nonfinite state at step {step}")
        if np.any(data.qpos < lower) or np.any(data.qpos > upper):
            raise ValueError(f"joint position limit exceeded at step {step}")
        if np.any(np.abs(data.qvel) > velocity):
            raise ValueError(f"joint velocity limit exceeded at step {step}")

    check_state(0)
    for i in range(steps):
        mj.mj_step1(model, data)
        if data.ncon or data.nefc:
            raise ValueError(f"contact or constraint at step {i}")
        time[i], q[i], dq[i] = data.time, data.qpos, data.qvel

        # Scale 1 Hz, 1 rad/s² excitation by inertia to avoid overdriving the wrist.
        mj.mj_mulM(model, data, tau[i], np.sin(2 * np.pi * time[i] + phases))
        tau[i] += data.qfrc_bias
        if not np.isfinite(tau[i]).all() or np.any(np.abs(tau[i]) > effort):
            raise ValueError(f"invalid torque or effort limit exceeded at step {i}")
        data.qfrc_applied[:] = tau[i]
        mj.mj_step2(model, data)
        # Euler advances q and dq, leaving qacc at the start of the step.
        ddq[i] = data.qacc
        if data.warning.number.any() or not np.isfinite(ddq[i]).all():
            raise ValueError(f"MuJoCo warning or nonfinite acceleration at step {i}")
        check_state(i + 1)

    return {"time": time, "q": q, "dq": dq, "ddq": ddq, "tau": tau}
