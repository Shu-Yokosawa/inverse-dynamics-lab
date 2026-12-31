"""Compare G1 kinematics and inverse dynamics without integration or contact."""

import json
import xml.etree.ElementTree as ET
from hashlib import sha256

import mujoco as mj
import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

import g1_model


SEED = 20270101
N_RANDOM = 32
LIMITS = {
    "position_m": 1e-9,
    "rotation_rad": 1e-9,
    "gravity_Nm": 1e-8,
    "dynamic_Nm": 1e-6,
    "axis": 1e-9,
    "passive_Nm": 1e-12,
}


def states(limits):
    """Each posture is tested both at rest and with independent dq and ddq."""
    rng = np.random.default_rng(SEED)
    lo, hi = limits.T
    for i in range(N_RANDOM + 1):
        q = np.zeros(7) if i == 0 else lo + (hi - lo) * rng.uniform(0.1, 0.9, 7)
        yield q, rng.uniform(-2, 2, 7), rng.uniform(-5, 5, 7)


def check_baseline(model, robot, names):
    """The pinned model assumes an ideal joint-side torque source."""
    if not (model.nq == model.nv == robot.nq == robot.nv == len(names) == 7):
        raise ValueError("expected seven fixed-base arm coordinates")
    if [model.joint(i).name for i in range(model.njnt)] != names or list(robot.names)[1:] != names:
        raise ValueError("unexpected joint order")
    bounds = np.column_stack([robot.lowerPositionLimit, robot.upperPositionLimit])
    if (not model.jnt_limited.all() or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1])
            or not np.allclose(model.jnt_range, bounds, rtol=0, atol=1e-12)):
        raise ValueError("invalid or inconsistent joint limits")
    for label, values in {
        "MuJoCo armature": model.dof_armature,
        "Pinocchio armature": robot.armature,
        "MuJoCo damping": model.dof_damping,
        "Pinocchio damping": robot.damping,
        "MuJoCo frictionloss": model.dof_frictionloss,
        "Pinocchio friction": robot.friction,
        "MuJoCo stiffness": model.jnt_stiffness,
    }.items():
        if np.any(values != 0):
            raise ValueError(f"{label} must be zero: {values}")
    for gravity in (model.opt.gravity, robot.gravity.linear):
        if not np.allclose(gravity, [0, 0, -9.81], rtol=0, atol=1e-12):
            raise ValueError(f"unexpected gravity: {gravity}")


def compare(urdf, model, robot):
    names = json.loads((g1_model.MODEL / "model.json").read_bytes())["active"]
    check_baseline(model, robot, names)
    data = mj.MjData(model)
    pdata = robot.createData()

    # MuJoCo fuses the fixed hand into its parent. Recover its frame from the URDF.
    mount = ET.fromstring(urdf).find("joint[@name='right_hand_palm_joint']")
    wrist = model.body(mount.find("parent").get("link")).id
    hand = robot.getFrameId(mount.find("child").get("link"))
    origin = mount.find("origin")
    offset = np.fromstring(origin.get("xyz"), sep=" ")
    rotation = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
    errors = {key: [] for key in LIMITS}
    postures = set()
    for index, (q, dq, ddq) in enumerate(states(model.jnt_range)):
        if not np.isfinite([q, dq, ddq]).all():
            raise ValueError(f"nonfinite input, sample {index}")
        if index == 0 and np.any(q):
            raise ValueError("first posture must be zero")
        postures.add(tuple(q))
        data.qpos[:] = q
        data.qvel[:] = 0
        data.qacc[:] = 0
        mj.mj_inverse(model, data)
        if data.nefc:
            raise ValueError(f"unexpected constraints at rest, sample {index}")
        gravity = pin.computeGeneralizedGravity(robot, pdata, q)
        errors["gravity_Nm"].append(np.abs(data.qfrc_inverse - gravity))

        if not np.any(dq) or not np.any(ddq):
            raise ValueError(f"expected nonzero velocity and acceleration, sample {index}")
        data.qvel[:] = dq
        data.qacc[:] = ddq
        mj.mj_inverse(model, data)
        if data.nefc:
            raise ValueError(f"unexpected constraints in motion, sample {index}")
        torque = pin.rnea(robot, pdata, q, dq, ddq)
        errors["dynamic_Nm"].append(np.abs(data.qfrc_inverse - torque))
        errors["passive_Nm"].append(np.abs(data.qfrc_passive))

        pin.framesForwardKinematics(robot, pdata, q)
        pose = pdata.oMf[hand]
        R = data.xmat[wrist].reshape(3, 3)
        delta = data.xpos[wrist] + R @ offset - pose.translation
        errors["position_m"].append(np.linalg.norm(delta))
        relative = (R @ rotation).T @ pose.rotation
        errors["rotation_rad"].append(Rotation.from_matrix(relative).magnitude())
        # The angular Jacobian columns are signed joint axes in world coordinates.
        J = pin.computeFrameJacobian(robot, pdata, q, hand, pin.LOCAL_WORLD_ALIGNED)
        errors["axis"].append(np.linalg.norm(data.xaxis - J[3:].T, axis=1))

    count = len(errors["dynamic_Nm"])
    if count != N_RANDOM + 1 or len(postures) != count:
        raise ValueError(f"expected {N_RANDOM + 1} distinct postures, got {len(postures)} in {count} samples")

    metrics = {}
    for key, samples in errors.items():
        values = np.asarray(samples)
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite {key}")
        worst = np.unravel_index(values.argmax(), values.shape)
        maximum = float(values[worst])
        metrics[key] = {
            "max": maximum, "limit": LIMITS[key], "sample": int(worst[0]),
            "joint": names[worst[1]] if values.ndim == 2 else None,
            "passed": maximum <= LIMITS[key],
        }
    return {
        "urdf_sha256": sha256(urdf).hexdigest(),
        "mujoco": mj.__version__, "pinocchio": pin.__version__,
        "seed": SEED, "postures": count, "metrics": metrics,
        "passed": all(item["passed"] for item in metrics.values()),
    }


def main():
    urdf = g1_model.prepare()
    model = mj.MjModel.from_xml_string(urdf.decode())
    robot = pin.buildModelFromXML(urdf.decode())
    report = compare(urdf, model, robot)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
