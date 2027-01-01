"""Non-contact, fixed-torso G1 trials with fourteen joint-side torque commands."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pinocchio as pin

import bimanual_model
import excitation
import inverse_study as c3
import pid_trial
import score
from pid_dataset import DT


SIDES = ("left", "right")
AXES = {"left": slice(0, 7), "right": slice(7, 14)}
MIRROR = np.array([1, -1, -1, 1, -1, 1, -1])


def loaded(urdf, masses):
    """Reuse the G1 4 cm sphere convention, with separate fixed mounts per side."""
    for side, mass in zip(SIDES, masses, strict=True):
        if mass == 0:
            continue
        root = ET.fromstring(excitation.with_payload(urdf, mass))
        name = side + "_payload"
        root.find("link[@name='payload']").set("name", name)
        mount = root.find("joint[@name='payload_mount']")
        mount.set("name", name + "_mount")
        mount.find("child").set("link", name)
        mount.find("parent").set("link", side + "_rubber_hand")
        urdf = ET.tostring(root)
    return urdf


def reference(motion):
    if motion not in (*SIDES, "both"):
        raise ValueError("unknown motion")
    # The same 2.5 s window covers the first half of the slow path and all of the fast one.
    targets = []
    for slow, fast in zip(c3.reference("slow"), c3.reference("fast"), strict=True):
        values = np.column_stack((slow[:len(fast)] * MIRROR, fast))
        for side in SIDES:
            if motion != "both" and motion != side:
                values[:, AXES[side]] = values[0, AXES[side]]
        targets.append(values)
    return tuple(targets)


def controller(reference_urdf, targets, effort):
    robot = pin.buildModelFromXML(reference_urdf.decode())
    if list(robot.names)[1:] != bimanual_model.names():
        raise ValueError("invalid controller joint order")
    data = robot.createData()
    kp, kd = np.tile(pid_trial.KP, 2), np.tile(pid_trial.KD, 2)
    q_ref, dq_ref, ddq_ref = targets

    def command(i, q, dq):
        ff = pin.rnea(robot, data, q_ref[i], dq_ref[i], ddq_ref[i])
        requested = ff + kp * (q_ref[i] - q) + kd * (dq_ref[i] - dq)
        if not np.isfinite(requested).all():
            raise ValueError("invalid bimanual torque")
        return requested, np.clip(requested, -effort, effort)
    return command


def simulate(plant, reference_urdf, targets):
    model = mj.MjModel.from_xml_string(plant.decode())
    robot = pin.buildModelFromXML(plant.decode())
    names = bimanual_model.names()
    if ([model.joint(i).name for i in range(model.njnt)] != names
            or list(robot.names)[1:] != names or model.nv != 14 or not model.jnt_limited.all()):
        raise ValueError("invalid plant joint order")
    if (len(targets) != 3 or targets[0].ndim != 2 or targets[0].shape[1] != 14
            or not len(targets[0]) or not np.isfinite(targets).all()):
        raise ValueError("invalid bimanual targets")
    velocity, effort = robot.velocityLimit.copy(), robot.effortLimit.copy()
    if (not np.isfinite([velocity, effort]).all() or np.any(velocity <= 0)
            or np.any(effort <= 0)):
        raise ValueError("invalid joint limits")
    command = controller(reference_urdf, targets, effort.copy())
    model.opt.timestep = DT
    model.opt.integrator = mj.mjtIntegrator.mjINT_EULER
    data = mj.MjData(model)
    data.qpos[:] = targets[0][0]
    steps = len(targets[0])
    q, dq, ddq, tau, requested = np.empty((5, steps, 14))

    def check():
        if score.check_state(model, data) or np.any(np.abs(data.qvel) > velocity):
            raise ValueError("invalid state or constraint in bimanual simulation")

    check()
    for i in range(steps):
        mj.mj_step1(model, data)
        check()
        q[i], dq[i] = data.qpos, data.qvel
        requested[i], tau[i] = command(i, q[i], dq[i])
        if not np.array_equal(tau[i], np.clip(requested[i], -effort, effort)):
            raise ValueError("invalid applied torque")
        data.qfrc_applied[:] = tau[i]
        mj.mj_step2(model, data)
        ddq[i] = data.qacc
        check()
    return dict(time=np.arange(steps) * DT, q=q, dq=dq, ddq=ddq, tau=tau,
                tau_requested=requested, names=np.asarray(names))
