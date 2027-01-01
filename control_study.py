"""Scorer-side closed-loop comparison of M1 PID and MIT command modes."""

import argparse
import io
import json
import math
import signal
import subprocess
import time
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
import pinocchio as pin

import excitation
import experiment_loop as loop
import g1_model
import lab
import mit_control
import pid_dataset
import pid_trial
import score
from trial_record import UNITS, digest


MODES = ("pid", "pid_pd", "mit_zero", "mit_nominal", "mit_identified")
TASKS = ("static", "medium")
DT = pid_dataset.DT
TOL = 1e-10
SECONDS = 120


def plant_cases(root, spec, urdf):
    """Only the trusted simulator loads the matching virtual plant definitions."""
    folder = f"scoring/{spec['id']}"
    manifest = json.loads(loop.read_regular(root, f"{folder}/manifest.json"),
                          object_pairs_hook=loop.unique_keys)
    expected = {"urdf": sha256(urdf).hexdigest(), "train/index.json": spec["train"],
                "validation/index.json": spec["validation"]}
    hashes = manifest["sha256"]
    if (manifest["reason"] != "completed" or manifest["id"] != spec["id"]
            or any(hashes[name] != value for name, value in expected.items())):
        raise ValueError("mismatched plant or observation splits")
    raw = loop.read_regular(root, f"{folder}/truth.json")
    if sha256(raw).hexdigest() != hashes["truth.json"]:
        raise ValueError("plant hash mismatch")
    cases = json.loads(raw, object_pairs_hook=loop.unique_keys)["cases"]
    if set(cases) != set(loop.CASES):
        raise ValueError("incomplete plant cases")
    return {case: score.parameters(cases[case]) for case in loop.CASES}


def controller(mode, timestamps):
    """Bind only the controller configuration, never the plant or its parameters."""
    def make(reference, dt, limits):
        if mode == "pid":
            law = pid_trial._controller(reference, dt, limits)
        elif mode == "pid_pd":
            law = pid_trial._controller(reference, dt, limits, ki=0, compensate=False)
        elif mode in MODES:
            law = mit_control.controller(None if mode == "mit_zero" else reference, dt, limits)
        else:
            raise ValueError("unknown control mode")

        def timed(*args):
            start = time.perf_counter_ns()
            result = law(*args)
            timestamps.append((start, time.perf_counter_ns()))
            return result

        return timed

    return make


def check_match(a, b, fields):
    errors = {}
    for key in fields:
        if a[key].shape != b[key].shape:
            raise ValueError(f"shape mismatch: {key}")
        errors[key] = float(np.max(np.abs(a[key] - b[key])))
        if not math.isfinite(errors[key]) or errors[key] > TOL:
            raise ValueError(f"control mismatch: {key}")
    if "tau_requested" in fields and not np.array_equal(
            a["tau_requested"] != a["tau"], b["tau_requested"] != b["tau"]):
        raise ValueError("saturation mismatch")
    return errors


def hand_poses(robot, q):
    data = robot.createData()
    hand = robot.getFrameId("right_rubber_hand")
    poses = []
    for sample in q:
        pin.framesForwardKinematics(robot, data, sample)
        poses.append(data.oMf[hand].copy())
    return poses


def metrics(obs, target, actual_hand, target_hand):
    delta = obs["q"] - target
    position = [a.translation - b.translation for a, b in zip(actual_hand, target_hand, strict=True)]
    rotation = [pin.log3(a.rotation.T @ b.rotation) for a, b in zip(actual_hand, target_hand, strict=True)]
    saturated = obs["tau_requested"] != obs["tau"]
    return {
        "joint_rmse_rad": float(np.sqrt(np.mean(delta**2))),
        "joint_max_rad": float(np.max(np.abs(delta))),
        "joint_rmse_by_axis_rad": np.sqrt(np.mean(delta**2, axis=0)).tolist(),
        "hand_rmse_m": float(np.sqrt(np.mean(np.sum(np.square(position), axis=1)))),
        "orientation_rmse_rad": float(np.sqrt(np.mean(np.sum(np.square(rotation), axis=1)))),
        "peak_Nm": float(np.max(np.abs(obs["tau"]))),
        "saturation_fraction": float(saturated.any(axis=1).mean()),
        "saturation_by_axis": saturated.mean(axis=0).tolist(),
    }


def summarize(rows):
    summary = {}
    for task in TASKS:
        summary[task] = {}
        for mode in MODES:
            group = [r["metrics"] for r in rows if r["task"] == task and r["mode"] == mode]
            if len(group) != len(loop.CASES):
                raise ValueError("incomplete control comparison")
            values = {key: math.fsum(r[key] for r in group) / len(group)
                      for key in ("joint_rmse_rad", "hand_rmse_m", "orientation_rmse_rad",
                                  "saturation_fraction")}
            for key in ("peak_Nm", "joint_max_rad"):
                values[key] = max(r[key] for r in group)
            summary[task][mode] = values
    return summary


def compare(urdf, plants, estimates, files, folder, report):
    robot = pin.buildModelFromXML(urdf.decode())
    for task in TASKS:
        target, velocity = pid_dataset.reference(task)
        desired = hand_poses(robot, target)
        for case in loop.CASES:
            mass, drag = plants[case]
            plant = excitation.with_payload(urdf, mass)
            identified = excitation.with_payload(urdf, estimates[case])
            trials = {}
            for mode in MODES:
                key = f"{task}-{case}-{mode}"
                report["current"] = key
                reference = identified if mode == "mit_identified" else urdf
                timestamps = []
                obs = pid_trial.simulate(plant, reference, drag, target, velocity, DT,
                                         controller_factory=controller(mode, timestamps))
                trials[mode] = obs
                if mode == "pid" and task == "medium":
                    with np.load(io.BytesIO(files[f"validation/{case}/medium.npz"])) as baseline:
                        report["pid_replay"][case] = check_match(obs, baseline, UNITS)
                if mode == "mit_zero":
                    report["equivalence"][key] = check_match(
                        trials["pid_pd"], obs, ("q", "dq", "tau_requested", "tau"))
                if mode == "mit_identified" and estimates[case] == 0:
                    check_match(trials["mit_nominal"], obs, (*UNITS, "tau_requested"))
                path = folder / f"{key}.npz"
                np.savez(path, **obs, q_ref=target, dq_ref=velocity)
                times = np.asarray(timestamps)
                elapsed = (times[:, 1] - times[:, 0]) / 1e6
                np.save(folder / f"{key}-clock.npy", times)
                report["timing_ms"][key] = {
                    "median": float(np.median(elapsed)), "p95": float(np.percentile(elapsed, 95)),
                    "max": float(elapsed.max()), "deadline_miss_fraction": float((elapsed > DT*1000).mean()),
                }
                report["trials"].append({
                    "task": task, "case": case, "mode": mode, "sha256": digest(path),
                    "metrics": metrics(obs, target, hand_poses(robot, obs["q"]), desired),
                })
    report.pop("current")
    report["summary"] = summarize(report["trials"])
    report["results_sha256"] = loop.fingerprint(report["trials"])


def experiment(alias, folder, report, deadline):
    raw = loop.read_regular(loop.ROOT, loop.LOCK)
    if sha256(raw).hexdigest() != loop.LOCK_SHA256:
        raise loop.Stop("lock_changed")
    lock = json.loads(raw)
    files = loop.snapshot(loop.ROOT, alias, lock)
    spec = lock["datasets"][alias]
    report.update(inputs=spec, lock_sha256=loop.LOCK_SHA256)
    fit = loop.stage(files, "fit", "both", deadline)
    if set(fit["parameters"]) != set(loop.CASES):
        raise ValueError("incomplete identification")
    estimates = {k: score.parameters(v)[0] for k, v in fit["parameters"].items()}
    report["fit_sha256"] = loop.fingerprint(fit)
    urdf = g1_model.prepare()
    plants = plant_cases(loop.ROOT, spec, urdf)
    compare(urdf, plants, estimates, files, folder, report)
    loop.remaining(deadline)


def run(alias):
    start = time.monotonic()
    folder = loop.ROOT / "scoring" / ("control-" + uuid4().hex[:12])
    if folder.parent.is_symlink():
        raise loop.Stop("forbidden_input")
    folder.mkdir(mode=0o700)
    report = {
        "issue": 8, "dataset": alias, "started_utc": datetime.now(UTC).isoformat(),
        "dt_s": DT, "kp": pid_trial.KP.tolist(), "kd": pid_trial.KD.tolist(),
        "pid_ki": pid_trial.KI.tolist(), "trials": [], "timing_ms": {},
        "equivalence": {}, "pid_replay": {}, "completed": False, **lab.provenance(),
    }
    report["packages"]["pin"] = version("pin")
    for name in ("pid_trial.py", "pid_dataset.py", "mit_control.py", "control_study.py", "experiment_loop.py"):
        report["sha256"][name] = digest(loop.ROOT / name)

    def timeout(*_):
        raise TimeoutError("control study timed out")

    previous = signal.signal(signal.SIGALRM, timeout)
    try:
        signal.alarm(SECONDS)
        experiment(alias, folder, report, start + SECONDS)
        report["completed"] = True
    except (loop.Stop, subprocess.SubprocessError, OSError, ValueError, KeyError, RuntimeError) as exc:
        report["error"] = str(exc)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    report["elapsed_s"] = time.monotonic() - start
    output = folder / "report.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return output, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("standard", "small"))
    path, result = run(parser.parse_args().dataset)
    print(path)
    if not result["completed"]:
        parser.exit(1, f"control study failed: {result['error']}\n")
