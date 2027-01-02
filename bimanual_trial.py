"""Non-contact, fixed-torso trials with fourteen joint-side torque commands."""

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


def _vector(values, size, label):
    vector = np.asarray(values)
    if vector.shape != (size,) or vector.dtype.kind not in "iuf" or not np.isfinite(vector).all():
        raise ValueError(f"expected {size} finite values for {label}")
    return vector.astype(float, copy=False)


def loaded(urdf, masses, *, frames=None, offset=None):
    """Attach 4 cm spheres at a shared local offset on the left and right frames."""
    frames = ("left_rubber_hand", "right_rubber_hand") if frames is None else frames
    links = {link.get("name") for link in ET.fromstring(urdf).findall("link")}
    if (len(frames) != 2 or frames[0] == frames[1] or any(f not in links for f in frames)
            or "right" in frames[0].split("_") or "left" in frames[1].split("_")):
        raise ValueError("expected distinct left and right payload frames in order")
    if offset is not None:
        offset = _vector(offset, 3, "payload offset")
    for side, mass, frame in zip(SIDES, _vector(masses, 2, "masses"), frames, strict=True):
        if mass == 0:
            continue
        root = ET.fromstring(excitation.with_payload(urdf, mass))
        name = side + "_payload"
        if name in links:
            raise ValueError(f"duplicate {name}")
        root.find("link[@name='payload']").set("name", name)
        mount = root.find("joint[@name='payload_mount']")
        mount.set("name", name + "_mount")
        mount.find("child").set("link", name)
        mount.find("parent").set("link", frame)
        if offset is not None:
            mount.find("origin").set("xyz", " ".join(str(x) if x else "0" for x in offset))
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


def controller(reference_urdf, targets, effort, *, names=None, kp=None, kd=None):
    robot = pin.buildModelFromXML(reference_urdf.decode())
    names = bimanual_model.names() if names is None else list(names)
    if list(robot.names)[1:] != names or not (robot.nq == robot.nv == len(names) == 14):
        raise ValueError("invalid controller joint order")
    if (len(targets) != 3 or targets[0].ndim != 2 or targets[0].shape[1] != 14
            or not len(targets[0]) or any(x.shape != targets[0].shape for x in targets)
            or not np.isfinite(targets).all()):
        raise ValueError("invalid bimanual targets")
    data = robot.createData()
    kp = np.tile(_vector(pid_trial.KP if kp is None else kp, 7, "kp"), 2)
    kd = np.tile(_vector(pid_trial.KD if kd is None else kd, 7, "kd"), 2)
    effort = _vector(effort, 14, "effort").copy()
    if np.any(kp < 0) or np.any(kd < 0) or np.any(effort <= 0):
        raise ValueError("expected nonnegative gains and positive effort limits")
    q_ref, dq_ref, ddq_ref = targets

    def command(i, q, dq):
        ff = pin.rnea(robot, data, q_ref[i], dq_ref[i], ddq_ref[i])
        requested = ff + kp * (q_ref[i] - q) + kd * (dq_ref[i] - dq)
        if not np.isfinite(requested).all():
            raise ValueError("invalid bimanual torque")
        return requested, np.clip(requested, -effort, effort)
    return command


def simulate(plant, reference_urdf, targets, *, names=None, kp=None, kd=None):
    model = mj.MjModel.from_xml_string(plant.decode())
    robot = pin.buildModelFromXML(plant.decode())
    names = bimanual_model.names() if names is None else list(names)
    if ([model.joint(i).name for i in range(model.njnt)] != names
            or list(robot.names)[1:] != names or not model.jnt_limited.all()
            or not (robot.nq == robot.nv == model.nq == model.nv == len(names) == 14)):
        raise ValueError("invalid plant joint order")
    velocity, effort = robot.velocityLimit.copy(), robot.effortLimit.copy()
    lower, upper = model.jnt_range.T
    if (not np.isfinite([lower, upper, velocity, effort]).all() or np.any(lower >= upper)
            or np.any(velocity <= 0) or np.any(effort <= 0)):
        raise ValueError("invalid joint limits")
    command = controller(reference_urdf, targets, effort, names=names, kp=kp, kd=kd)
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
        demand, applied = command(i, q[i], dq[i])
        if (np.shape(demand) != (14,) or np.shape(applied) != (14,)
                or not np.isfinite([demand, applied]).all()
                or not np.array_equal(applied, np.clip(demand, -effort, effort))):
            raise ValueError("invalid applied torque")
        requested[i], tau[i] = demand, applied
        data.qfrc_applied[:] = tau[i]
        mj.mj_step2(model, data)
        ddq[i] = data.qacc
        check()
        if not np.array_equal(data.qfrc_applied, tau[i]):
            raise ValueError("applied torque changed during integration")
    # mj_step2 leaves contacts at the start of the step. Inspect the terminal pose too.
    mj.mj_fwdPosition(model, data)
    check()
    return dict(time=np.arange(steps) * DT, q=q, dq=dq, ddq=ddq, tau=tau,
                tau_requested=requested, names=np.asarray(names))
