"""OpenArm v10 unilateral load identification and bimanual tracking (#20)."""

import json
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

import bimanual_study as study
import bimanual_trial as trial
import inverse_study as c3
import openarm_model as model
from pid_dataset import DT


SEED = 20001
FRAMES = tuple(f"openarm_{s}_hand_tcp" for s in model.SIDES)
KP = (36., 80., 30., 35., 2., 4., 4.)
KD = (0.23, 2.5, 0.23, 1.9, 0.05, 0.2, 0.2)
DELTA = np.array([0.14, 0.12, -0.14, 0.18, 0.18, -0.16, -0.20,
                  -0.14, -0.12, 0.14, 0.18, -0.18, 0.16, 0.20])
CYCLES = np.array([1, 2] * 7)


def single(urdf, side):
    """Make an independent seven-coordinate reference by locking the opposite arm."""
    root = ET.fromstring(urdf)
    active = model.NAMES[trial.AXES[side]]
    for joint in root.findall("joint[@type='revolute']"):
        if joint.get("name") in active:
            continue
        limit = joint.find("limit")
        if not float(limit.get("lower")) <= 0 <= float(limit.get("upper")):
            raise ValueError("cannot lock arm at zero")
        joint.set("type", "fixed")
        joint[:] = [v for v in joint if v.tag in ("origin", "parent", "child")]
    return ET.tostring(root)


def reference(center, motion):
    if motion not in study.MOTIONS:
        raise ValueError("unknown motion")
    delta = DELTA.copy()
    for side, axes in trial.AXES.items():
        if motion not in ("both", side):
            delta[axes] = 0.
    t = np.maximum(0, np.arange(-c3.HOLD, round(2 / DT)))[:, None] * DT
    rate = np.pi * CYCLES / 2
    s, c = np.sin(rate * t), np.cos(rate * t)
    return (center + delta * s**4,
            4 * delta * rate * s**3 * c,
            4 * delta * rate**2 * s**2 * (3 * c**2 - s**2))


def setup():
    nominal = model.prepare()
    robot = pin.buildModelFromXML(nominal.decode())
    lo, hi = robot.lowerPositionLimit, robot.upperPositionLimit
    center = (lo + hi) / 2
    poses = lo + (hi - lo) * np.random.default_rng(SEED).uniform(0.3, 0.7, (8, 14))
    targets = {motion: reference(center, motion) for motion in study.MOTIONS}
    for q, dq, _ in targets.values():
        if np.any(q <= lo) or np.any(q >= hi) or np.any(np.abs(dq) > robot.velocityLimit):
            raise ValueError("reference outside OpenArm joint limits")
    models = {s: single(nominal, s) for s in model.SIDES}
    models["both"] = nominal
    return study.Setup(models, model.NAMES, poses, targets, FRAMES, (0., 0., 0.), KP, KD)


def experiment(folder, report, deadline):
    config = setup()
    robot = pin.buildModelFromXML(config.models["both"].decode())
    report["config"] = {
        "seed": SEED, "joint_names": config.names, "frames": config.frames,
        "offset_m": config.offset, "kp": config.kp, "kd": config.kd, "dt_s": DT,
        "velocity_limits_rad_s": robot.velocityLimit.tolist(), "effort_limits_Nm": robot.effortLimit.tolist(),
        "lower_rad": robot.lowerPositionLimit.tolist(), "upper_rad": robot.upperPositionLimit.tolist(),
    }
    study.run_matrix(folder, report, deadline, config, detailed=True)


if __name__ == "__main__":
    path, result = c3.run_study("openarm-payload", 20, 180, experiment, (
        "openarm_payload.py", "openarm_model.py", "openarm_inertia.py", "bimanual_fit.py",
        "bimanual_trial.py", "bimanual_study.py", "models/openarm/model.json",
        "models/openarm/corrected.urdf", "models/openarm/LICENSE.txt"))
    print(path)
    if not result["completed"]:
        sys.exit(result["error"])
    print(json.dumps(result["summary"], indent=2))
    if not result["summary"]["passed"]:
        sys.exit(2)
