"""Inspect OpenArm inertias before admitting a revision to engine comparisons."""

import json
import signal
import sys
import time
import warnings
import xml.etree.ElementTree as ET
from hashlib import sha256
from uuid import uuid4

import mujoco as mj
import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation

import experiment_loop as loop
import lab
import openarm_model as model
from openarm_inertia import composite, inspect_links
from trial_record import digest


SEED = 19001
LIMITS = {"mass_kg": 1e-9, "com_m": 1e-8, "inertia_kg_m2": 1e-8,
          "joint_limits": 1e-9, "axis": 1e-9, "tcp_m": 1e-8,
          "tcp_rad": 1e-7, "gravity_Nm": 1e-6, "dynamic_Nm": 1e-6}


def wrist_change(original, corrected):
    result = {}
    for side in model.SIDES:
        name = f"openarm_{side}_link7"
        m, c, tensor = composite(original, name)
        other_m, other_c, other_tensor = composite(corrected, name)
        result[side] = {"mass_kg": other_m, "com_m": other_c.tolist(),
                        "mass_delta_kg": other_m - m, "com_delta_m": (other_c - c).tolist(),
                        "inertia_delta_kg_m2": (other_tensor - tensor).tolist()}
    return result


def tcp_offset(root, side):
    """Recover the TCP transform of the fixed links fused by MuJoCo."""
    offset, rotation = np.zeros(3), np.eye(3)
    parent = f"openarm_{side}_link7"
    for child in (f"openarm_{side}_hand", f"openarm_{side}_hand_tcp"):
        joint = root.find(f"joint/child[@link='{child}']/..")
        if joint.get("type") != "fixed" or joint.find("parent").get("link") != parent:
            raise ValueError("unexpected TCP chain")
        origin = joint.find("origin")
        offset += rotation @ np.fromstring(origin.get("xyz"), sep=" ")
        rotation = rotation @ Rotation.from_euler(
            "xyz", np.fromstring(origin.get("rpy"), sep=" ")).as_matrix()
        parent = child
    return offset, rotation


def states(bounds):
    rng = np.random.default_rng(SEED)
    lo, hi = bounds.T
    for i in range(33):
        q = (lo + hi) / 2 if i == 0 else lo + (hi - lo) * rng.uniform(.1, .9, 14)
        yield q, rng.uniform(-2., 2., 14), rng.uniform(-5., 5., 14)


def compare(urdf):
    root = ET.fromstring(urdf)
    arm = mj.MjModel.from_xml_string(urdf.decode())
    robot = pin.buildModelFromXML(urdf.decode())
    if (not (arm.nq == arm.nv == robot.nq == robot.nv == 14)
            or [arm.joint(i).name for i in range(arm.njnt)] != model.NAMES
            or list(robot.names)[1:] != model.NAMES or not arm.jnt_limited.all()
            or np.any(arm.jnt_type != mj.mjtJoint.mjJNT_HINGE)):
        raise ValueError("unexpected OpenArm joint layout")
    if any(np.any(a) for a in (arm.dof_armature, arm.dof_damping, arm.dof_frictionloss,
                               arm.jnt_stiffness, robot.armature, robot.damping, robot.friction)):
        raise ValueError("unexpected passive terms")
    maximum = {key: 0. for key in LIMITS}

    def record(key, error):
        value = float(np.max(np.abs(error)))
        if not np.isfinite(value):
            raise ValueError(f"invalid {key}")
        maximum[key] = max(maximum[key], value)

    inventory = []
    for i, name in enumerate(model.NAMES):
        joint = root.find(f"joint[@name='{name}']")
        child = joint.find("child").get("link")
        body = arm.body(child)
        inertia = robot.inertias[i + 1]
        mass, com, tensor = composite(urdf, child)
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, body.iquat)
        R = rotation.reshape(3, 3)
        for m, c, I in ((body.mass[0], body.ipos, R @ np.diag(body.inertia) @ R.T),
                        (inertia.mass, inertia.lever, inertia.inertia)):
            record("mass_kg", m - mass)
            record("com_m", c - com)
            record("inertia_kg_m2", I - tensor)
        limits = np.array([float(joint.find("limit").get(k)) for k in
                           ("lower", "upper", "velocity", "effort")])
        if not (limits[0] < limits[1] and np.all(limits[2:] > 0)):
            raise ValueError("invalid joint limits")
        # MuJoCo qfrc_applied has no velocity or torque limiter.
        record("joint_limits", arm.jnt_range[i] - limits[:2])
        record("joint_limits", np.array([robot.lowerPositionLimit[i], robot.upperPositionLimit[i],
                                        robot.velocityLimit[i], robot.effortLimit[i]]) - limits)
        axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
        record("axis", arm.jnt_axis[i] - axis)
        inventory.append({"joint": name, "child": child, "axis": axis.tolist(),
                          "limits": limits.tolist(), "mass_kg": mass,
                          "com_m": com.tolist(), "inertia_kg_m2": tensor.tolist()})
    moving_mass = sum(row["mass_kg"] for row in inventory)
    record("mass_kg", pin.computeTotalMass(robot) - moving_mass)
    record("mass_kg", arm.body_mass[1:].sum() - moving_mass)

    data, pdata = mj.MjData(arm), robot.createData()
    frames = {}
    for side in model.SIDES:
        frame = robot.getFrameId(f"openarm_{side}_hand_tcp")
        if frame >= robot.nframes:
            raise ValueError("missing hand TCP")
        frames[side] = (arm.body(f"openarm_{side}_link7").id, frame, *tcp_offset(root, side))
    for q, dq, ddq in states(arm.jnt_range):
        data.qpos[:] = q
        for key, v, a in (("gravity_Nm", 0., 0.), ("dynamic_Nm", dq, ddq)):
            data.qvel[:] = v
            data.qacc[:] = a
            mj.mj_inverse(arm, data)
            if data.warning.number.any() or data.ncon or data.nefc or np.any(data.qfrc_passive):
                raise ValueError("unexpected warning, constraint or passive force")
            tau = (pin.computeGeneralizedGravity(robot, pdata, q) if key == "gravity_Nm"
                   else pin.rnea(robot, pdata, q, dq, ddq))
            record(key, data.qfrc_inverse - tau)
        pin.framesForwardKinematics(robot, pdata, q)
        for side, (body, frame, offset, axes) in frames.items():
            pose = pdata.oMf[frame]
            R = data.xmat[body].reshape(3, 3)
            record("tcp_m", np.linalg.norm(data.xpos[body] + R @ offset - pose.translation))
            record("tcp_rad", Rotation.from_matrix((R @ axes).T @ pose.rotation).magnitude())
            jac = pin.computeFrameJacobian(robot, pdata, q, frame, pin.LOCAL_WORLD_ALIGNED)
            expected = np.zeros((14, 3))
            part = slice(0, 7) if side == "left" else slice(7, 14)
            expected[part] = data.xaxis[part]
            record("axis", np.linalg.norm(jac[3:].T - expected, axis=1))
    return {"maximum": maximum, "moving_mass_kg": moving_mass, "inventory": inventory,
            "passed": all(v <= LIMITS[k] for k, v in maximum.items())}


def evaluate(urdf):
    links = inspect_links(urdf)
    invalid = [name for name, row in links.items() if not row["passed"]]
    result = {"links": links, "invalid": invalid, "fixed_sha256": sha256(urdf).hexdigest(),
              "dynamics": None, "passed": False}
    if invalid:
        return result
    if len(links) != 23 or not set(model.FINGERS).issubset(links):
        raise ValueError("incomplete OpenArm inertias")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result["dynamics"] = compare(urdf)
    result["warnings"] = [str(w.message) for w in caught]
    result["passed"] = result["dynamics"]["passed"] and not caught
    return result


def study():
    urdfs = {key: model.description(key) for key in model.REVISIONS}
    results = {key: evaluate(urdf) for key, urdf in urdfs.items()}
    results["wrist_change"] = wrist_change(urdfs["upstream"], urdfs["corrected"])
    return results


def run():
    start = time.monotonic()
    folder = loop.ROOT / "scoring" / ("openarm-" + uuid4().hex[:12])
    if folder.parent.is_symlink():
        raise loop.Stop("forbidden_input")
    folder.mkdir(mode=0o700, parents=True)
    report = {"issue": 19, "seed": SEED, "postures": 33, "limits": LIMITS,
              "completed": False, **lab.provenance()}
    report["packages"]["pin"] = pin.__version__
    for name in ("openarm_inertia.py", "openarm_model.py", "openarm_study.py",
                 "models/openarm/model.json", "models/openarm/LICENSE.txt",
                 "models/openarm/upstream.urdf", "models/openarm/corrected.urdf"):
        report["sha256"][name] = digest(loop.ROOT / name)

    def timeout(*_):
        raise TimeoutError("OpenArm study timed out")

    previous = signal.signal(signal.SIGALRM, timeout)
    try:
        signal.alarm(180)
        report["results"] = study()
        report["results_sha256"] = loop.fingerprint(report["results"])
        report["completed"] = True
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        report["error"] = str(exc)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    report["elapsed_s"] = time.monotonic() - start
    path = folder / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path, report


if __name__ == "__main__":
    path, result = run()
    print(path)
    if not result["completed"]:
        sys.exit(result["error"])
    for key in model.REVISIONS:
        row = result["results"][key]
        print(key, "passed" if row["passed"] else "rejected", row["invalid"])
    if not result["results"]["corrected"]["passed"]:
        sys.exit(2)
