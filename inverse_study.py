"""C3 closed-loop study of reference dynamics and payload identification."""

import json
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from uuid import uuid4

import numpy as np
import pinocchio as pin

import control_study
import experiment_loop as loop
import g1_model
import inertia_score
import inertia_study
import inverse_control
import lab
import mit_control
import pid_trial
from pid_dataset import DT
from trial_record import digest


SECONDS = 180
HOLD = round(0.5 / DT)
DURATIONS = {"slow": 4., "fast": 2.}
CYCLES = np.array([2, 3, 2, 3, 4, 5, 4])
MODES = ("gravity_nominal", "gravity_identified", "inverse_nominal", "inverse_identified")
BASELINES = ("gravity_identified", "inverse_nominal")


def reference(speed):
    """Time-scale one path with zero speed and acceleration at both ends."""
    duration = DURATIONS[speed]
    t = np.maximum(0, np.arange(-HOLD, round(duration / DT)))[:, None] * DT
    start = np.array([0.05, -0.28, 0.1, 0.65, 0.03, 0.05, 0.02])
    delta = np.array([-0.16, 0.13, 0.2, 0.28, -0.5, 0.4, -0.45])
    rate = np.pi * CYCLES / duration
    s, c = np.sin(rate * t), np.cos(rate * t)
    return (start + delta * s**4,
            4 * delta * rate * s**3 * c,
            4 * delta * rate**2 * s**2 * (3 * c**2 - s**2))


def phase_lag(actual, target):
    """Signed lag at each axis's fundamental over an integer number of cycles."""
    def coefficients(q):
        return np.fft.rfft(q, axis=0)[CYCLES, np.arange(7)]

    measured, desired = coefficients(actual), coefficients(target)
    if np.any(np.abs(measured) < 1e-10) or np.any(np.abs(desired) < 1e-10):
        raise ValueError("undefined fundamental phase")
    return np.angle(desired * measured.conj()).tolist()


def controller(law, acceleration, timestamps):
    def make(reference_model, dt, limits):
        if law == "inverse":
            command = inverse_control.controller(reference_model, dt, limits, acceleration)
        elif law == "gravity":
            command = mit_control.controller(reference_model, dt, limits)
        else:
            raise ValueError("unknown control law")

        def timed(*args):
            start = time.perf_counter_ns()
            result = command(*args)
            timestamps.append((start, time.perf_counter_ns()))
            return result

        return timed
    return make


def metrics(robot, obs, target, desired):
    actual = control_study.hand_poses(robot, obs["q"])
    # Cross-check pre-step states against URDF limits loaded through Pinocchio.
    excess = {
        "position_rad": np.maximum(robot.lowerPositionLimit - obs["q"], obs["q"] - robot.upperPositionLimit),
        "velocity_rad_s": np.abs(obs["dq"]) - robot.velocityLimit,
        "torque_Nm": np.abs(obs["tau"]) - robot.effortLimit,
    }
    result = {"violations": sum(int(np.count_nonzero(v > 0)) for v in excess.values()),
              "max_excess": {k: float(v.max(initial=0)) for k, v in excess.items()}}
    if result["violations"]:
        raise ValueError(f"URDF limits exceeded: {result['max_excess']}")
    for key, part in (("hold", slice(HOLD)), ("motion", slice(HOLD, None))):
        samples = {k: v[part] for k, v in obs.items()}
        result[key] = control_study.metrics(samples, target[part], actual[part], desired[part])
        delta = samples["q"] - target[part]
        result[key]["joint_max_by_axis_rad"] = np.abs(delta).max(axis=0).tolist()
    result["motion"]["phase_lag_rad"] = phase_lag(obs["q"][HOLD:], target[HOLD:])
    return result


def summarize(rows):
    cases = tuple(inertia_study.cases())
    index = {(r["speed"], r["mode"], r["case"]): r for r in rows}
    expected = {(s, m, c) for s in DURATIONS for m in MODES for c in cases}
    if len(rows) != len(expected) or set(index) != expected:
        raise ValueError("incomplete or duplicated trial matrix")
    violations = sum(r["violations"] for r in rows)
    passed = violations == 0
    summary = {}
    for speed in DURATIONS:
        groups = {mode: [index[speed, mode, case] for case in cases] for mode in MODES}
        errors = {mode: np.array([r["motion"]["joint_rmse_rad"] for r in group])
                  for mode, group in groups.items()}
        means = {mode: float(v.mean()) for mode, v in errors.items()}
        comparisons = {}
        for baseline in BASELINES:
            candidate = "inverse_identified"
            wins = int(np.count_nonzero(errors[candidate] < errors[baseline]))
            saturation_ok = all(
                a[part]["saturation_fraction"] <= b[part]["saturation_fraction"]
                for a, b in zip(groups[candidate], groups[baseline], strict=True)
                for part in ("hold", "motion"))
            comparisons[baseline] = {"improved_cases": wins, "saturation_ok": saturation_ok}
            passed &= saturation_ok
            if speed == "fast":
                passed &= wins >= 5 and means[candidate] <= 0.8 * means[baseline]
            elif baseline == "gravity_identified":
                passed &= means[candidate] <= 1.05 * means[baseline]
        summary[speed] = {"motion_rmse_rad": means, "comparisons": comparisons}
    return {"passed": passed, "violations": violations, **summary}


def prepare_cases(folder, report, deadline):
    """Freeze the same training-only estimates before either C3 or C4 evaluation."""
    urdf = g1_model.prepare()
    report["nominal_sha256"] = sha256(urdf).hexdigest()
    labels = inertia_study.cases()
    hashes = inertia_study.generate(urdf, labels, folder)
    report["observations"] = hashes
    fits = inertia_study.train(folder, hashes, tuple(labels), "forward", deadline)
    estimates = {case: fits[case]["forward"] for case in labels}
    path = folder / "estimates.json"
    path.write_text(json.dumps(estimates, indent=2, allow_nan=False) + "\n")
    report["estimates_sha256"] = digest(path)
    return urdf, labels, estimates


def experiment(folder, report, deadline):
    urdf, labels, estimates = prepare_cases(folder, report, deadline)
    robot = pin.buildModelFromXML(urdf.decode())
    for speed in DURATIONS:
        q, dq, ddq = reference(speed)
        if ddq.shape != q.shape:
            raise ValueError("target acceleration length mismatch")
        desired = control_study.hand_poses(robot, q)
        for case, parameters in labels.items():
            plant, _ = inertia_study.plant(urdf, *parameters)
            fit = estimates[case]
            identified = inertia_score.rebuild(urdf, fit["payload"], fit["tensor"])
            for mode in MODES:
                loop.remaining(deadline)
                key = f"{speed}-{case}-{mode}"
                report["current"] = key
                law, model = mode.split("_")
                timestamps = []
                obs = pid_trial.simulate(
                    plant, identified if model == "identified" else urdf, 0., q, dq, DT,
                    controller_factory=controller(law, ddq, timestamps))
                times = np.asarray(timestamps)
                elapsed = (times[:, 1] - times[:, 0]) / 1e6
                np.save(folder / f"{key}-clock.npy", times)
                report["timing_ms"][key] = {
                    "median": float(np.median(elapsed)), "p95": float(np.percentile(elapsed, 95)),
                    "max": float(elapsed.max()), "deadline_miss_fraction": float((elapsed > DT*1000).mean()),
                }
                path = folder / f"{key}.npz"
                np.savez(path, **obs, q_ref=q, dq_ref=dq, ddq_ref=ddq)
                report["trials"].append({
                    "speed": speed, "case": case, "mode": mode, "sha256": digest(path),
                    **metrics(robot, obs, q, desired),
                })
    report.pop("current")
    report["summary"] = summarize(report["trials"])
    report["results_sha256"] = loop.fingerprint([report["observations"], estimates, report["trials"], report["summary"]])
    loop.remaining(deadline)


def run():
    return run_study("inverse", 15, SECONDS, experiment)


def run_study(prefix, issue, seconds, evaluate, extra_files=()):
    start = time.monotonic()
    folder = loop.ROOT / "scoring" / (prefix + "-" + uuid4().hex[:12])
    if folder.parent.is_symlink():
        raise loop.Stop("forbidden_input")
    folder.mkdir(mode=0o700, parents=True)
    report = {"issue": issue, "started_utc": datetime.now(UTC).isoformat(),
              "completed": False, "timing_ms": {}, "trials": [], **lab.provenance()}
    for name in (*inertia_study.WORKER, "inertia_study.py", "inertia_score.py", "pid_trial.py",
                 "pid_dataset.py", "com_study.py", "com_score.py", "score.py", "experiment_loop.py",
                 "observation_study.py", "excitation.py", "control_study.py", "mit_control.py",
                 "inverse_control.py", "inverse_study.py", *extra_files):
        report["sha256"][name] = digest(loop.ROOT / name)
    report["packages"].update({key: version(key) for key in ("pin", "scipy")})

    def timeout(*_):
        raise TimeoutError(f"{prefix} study timed out")

    previous = signal.signal(signal.SIGALRM, timeout)
    try:
        signal.alarm(seconds)
        evaluate(folder, report, start + seconds)
        report["completed"] = True
    except (loop.Stop, subprocess.SubprocessError, OSError, ValueError, RuntimeError, KeyError) as exc:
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
    print(json.dumps(result["summary"], indent=2))
