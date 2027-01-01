"""Torque PID with nominal gravity compensation for the G1 right arm."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


# Shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw. Joint-side SI units.
KP = np.array([120, 100, 25, 55, 2, 10, 3])
KI = np.array([40, 34, 8, 20, 0.5, 3.5, 1])
KD = np.array([6, 5, 0.8, 1.8, 0.03, 0.2, 0.065])


def _controller(nominal, dt_s, effort, *, ki=KI, compensate=True):
    gravity = mj.MjData(nominal) if compensate else None
    integral = np.zeros(7)

    def command(q, dq, target, target_velocity):
        # This separate model always has zero velocity, so bias is gravity only.
        bias = 0.0
        if gravity is not None:
            gravity.qpos[:] = q
            mj.mj_step1(nominal, gravity)
            if gravity.warning.number.any():
                raise ValueError("nominal model warning")
            bias = gravity.qfrc_bias
        error = target - q
        requested = bias + KP * error + ki * integral + KD * (target_velocity - dq)
        if not np.isfinite(requested).all():
            raise ValueError("invalid PID torque")
        applied = np.clip(requested, -effort, effort)
        # Freeze only the integrators that would drive saturation further.
        integral[:] += dt_s * np.where((requested - applied) * error > 0, 0, error)
        return requested, applied

    return command


def simulate(plant_urdf: bytes, nominal_urdf: bytes, viscosity: float,
             q_ref: np.ndarray, dq_ref: np.ndarray, dt_s: float, *,
             controller_factory=_controller, coulomb_Nm: float = 0.0) -> dict[str, np.ndarray]:
    """Return pre-integration samples. tau excludes the plant's passive elbow drag."""
    if type(coulomb_Nm) not in (float, int) or not np.isfinite(coulomb_Nm) or coulomb_Nm < 0:
        raise ValueError("invalid Coulomb friction")
    if not np.isfinite([viscosity, dt_s]).all() or viscosity < 0 or dt_s <= 0:
        raise ValueError("invalid viscosity or timestep")
    if (q_ref.ndim != 2 or q_ref.shape[1] != 7 or len(q_ref) == 0
            or dq_ref.shape != q_ref.shape or not np.isfinite([q_ref, dq_ref]).all()):
        raise ValueError("expected finite N x 7 reference trajectories")

    plant = mj.MjModel.from_xml_string(plant_urdf.decode())
    nominal = mj.MjModel.from_xml_string(nominal_urdf.decode())
    names = [nominal.joint(i).name for i in range(nominal.njnt)]
    if (not (plant.nq == plant.nv == nominal.nq == nominal.nv == len(names) == 7)
            or [plant.joint(i).name for i in range(plant.njnt)] != names
            or names[3] != "right_elbow_joint" or not plant.jnt_limited.all()):
        raise ValueError("expected matching seven-axis G1 right-arm models")
    root = ET.fromstring(plant_urdf)
    limits = [root.find(f"joint[@name='{name}']/limit") for name in names]
    velocity = np.array([float(limit.get("velocity", "nan")) for limit in limits])
    effort = np.array([float(limit.get("effort", "nan")) for limit in limits])
    lower, upper = plant.jnt_range.T
    if (not np.isfinite([lower, upper, velocity, effort]).all() or np.any(lower >= upper)
            or np.any(velocity <= 0) or np.any(effort <= 0)):
        raise ValueError("invalid joint limits")
    command = controller_factory(nominal, dt_s, effort.copy())
    plant.opt.integrator = mj.mjtIntegrator.mjINT_EULER
    plant.opt.timestep = dt_s
    data = mj.MjData(plant)
    data.qpos[:] = q_ref[0]
    time = np.empty(len(q_ref))
    q, dq, ddq, tau, requested = np.empty((5, len(q_ref), 7))

    def check_state(i):
        if data.warning.number.any() or not np.isfinite([data.qpos, data.qvel, data.qacc]).all():
            raise ValueError(f"MuJoCo warning or nonfinite state at step {i}")
        if np.any(data.qpos < lower) or np.any(data.qpos > upper):
            raise ValueError(f"joint position limit exceeded at step {i}")
        if np.any(np.abs(data.qvel) > velocity):
            raise ValueError(f"joint velocity limit exceeded at step {i}")

    check_state(0)
    for i in range(len(time)):
        mj.mj_step1(plant, data)
        if data.ncon or data.nefc:
            raise ValueError(f"contact or constraint at step {i}")
        time[i], q[i], dq[i] = data.time, data.qpos, data.qvel
        demand, applied = command(q[i], dq[i], q_ref[i], dq_ref[i])
        if (np.shape(demand) != (7,) or np.shape(applied) != (7,)
                or not np.isfinite([demand, applied]).all()
                or not np.array_equal(applied, np.clip(demand, -effort, effort))):
            raise ValueError(f"invalid controller torque at step {i}")
        requested[i], tau[i] = demand, applied
        data.qfrc_applied[:] = tau[i]
        data.qfrc_applied[3] -= viscosity * dq[i, 3]
        if coulomb_Nm:
            data.qfrc_applied[3] -= coulomb_Nm * np.tanh(dq[i, 3] / 0.05)
        mj.mj_step2(plant, data)
        ddq[i] = data.qacc
        check_state(i + 1)

    return {"time": time, "q": q, "dq": dq, "ddq": ddq,
            "tau": tau, "tau_requested": requested}
