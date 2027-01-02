"""Offline check of segmented derivatives against analytic synthetic trajectories."""

import argparse
import json
import signal
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import numpy as np

import experiment_loop as loop
import log_acceleration
import log_intake
from log_intake_study import example, write_example
from trial_record import digest


def session(seed, noisy, n=1001):
    """Return synthetic intake inputs and separate scoring-only ground truth."""
    meta, header, _ = example(("q", "dq", "joint_torque", "torque_command"))
    meta["session_id"] = f"motion-{seed}-{int(noisy)}"
    for joint in meta["joints"]:
        joint.update(direction=1, zero_rad=0.)
    specs = meta["signals"]
    for key, unit in zip(specs, ("rad", "rad/s", "N*m", "N*m"), strict=True):
        specs[key]["unit"] = unit
    specs["joint_torque"]["calibration"].update(scale=[1.] * 14, bias_Nm=[0.] * 14)
    rng = np.random.default_rng(seed)
    ns = 1700000000000000000 + np.arange(n) * 2000000
    if seed == 2302:
        ns += rng.integers(-80000, 80001, size=n)
    t = (ns - ns[0])[:, None] / 1e9
    omega = 2 * np.pi * rng.permutation(np.linspace(.4, 2., 14))
    phase = t * omega + rng.uniform(-np.pi, np.pi, 14)
    q0 = [-1, -1.3, 0, 1, 0, 0, 0, 1, 1.3, 0, 1, 0, 0, 0]
    q = q0 + .08 * np.sin(phase)
    dq = .08 * omega * np.cos(phase)
    if noisy:
        dq += rng.normal(0., .003, dq.shape)
    truth = -.08 * omega ** 2 * np.sin(phase)
    # Torque channels exercise intake and limits only. This is a kinematic study.
    rows = [header[0]]
    for stamp, pos, vel in zip(ns, q, dq, strict=True):
        rows.append([str(stamp), str(stamp + 100000)] + list(map(str, pos)) +
                    list(map(str, vel)) + ["0.1"] * 14 + ["0.2"] * 14)
    return meta, rows, truth


def pipeline(root, meta, rows):
    source = root / uuid4().hex
    write_example(source, meta, rows)
    folder, _ = log_intake.save(source, root)
    out, report = log_acceleration.save(folder, root)
    with np.load(out / "acceleration.npz", allow_pickle=False) as data:
        return report, {key: data[key] for key in ("time_ns", "dq", "ddq", "valid", "accepted")}


def score(root, seed, noisy):
    meta, rows, truth = session(seed, noisy)
    report, data = pipeline(root, meta, rows)
    i = np.flatnonzero(data["accepted"])
    ns, dq = data["time_ns"], data["dq"]
    if not np.array_equal(i, np.arange(5, len(ns) - 5)):
        return {"passed": False, "valid_fraction": report["valid_fraction"]}
    dt = (ns[i + 1] - ns[i - 1]) / 1e9
    central = (dq[i + 1] - dq[i - 1]) / dt[:, None]

    def rmse(values):
        return np.sqrt(np.mean((values - truth[i]) ** 2, axis=0))

    baseline, estimate = rmse(central), rmse(data["ddq"][i])
    threshold = .6 * baseline if noisy else 1e-3
    return {
        "seed": seed, "noise_std_rad_s": .003 if noisy else 0.,
        "valid_fraction": report["valid_fraction"], "accepted_count": len(i),
        "central_rmse": baseline.tolist(), "cubic_rmse": estimate.tolist(),
        "source": report["source"], "acceleration_sha256": report["acceleration_sha256"],
        "passed": bool(report["valid_fraction"] >= .98 and np.all(estimate <= threshold)),
    }


def boundaries(root):
    checks = {}
    for kind in ("uncalibrated_torque", "sync_unverified", "short", "missing_dq",
                 "missing_tau", "tau_limit", "torque_command_limit", "time_gap", "period_deviation"):
        meta, rows, _ = session(2300, False, 10 if kind == "short" else 101)
        center = 45
        if kind == "uncalibrated_torque":
            del meta["signals"]["joint_torque"]["calibration"]
        elif kind == "sync_unverified":
            meta["clock"]["synchronized"] = False
        elif kind in ("time_gap", "period_deviation"):
            shift = 2000000 if kind == "time_gap" else 400000
            for row in rows[center + 1:]:
                for k in (0, 1):
                    row[k] = str(int(row[k]) + shift)
        elif kind != "short":
            column = {"missing_dq": 16, "missing_tau": 30, "tau_limit": 30,
                      "torque_command_limit": 44}[kind]
            rows[center + 1][column] = "" if kind.startswith("missing") else "-40"

        report, data = pipeline(root, meta, rows)
        expected = []
        delta = 0.
        if kind not in ("short", "sync_unverified", "uncalibrated_torque"):
            split_only = kind in ("time_gap", "period_deviation")
            expected = [[5, 40], [50 if split_only else 51, 96]]
            # Change only the far side. No value in the first windowed run may move.
            for row in rows[center + 1 + int(not split_only):]:
                row[16:30] = ["3.0"] * 14
            _, altered = pipeline(root, meta, rows)
            delta = float(np.max(np.abs(altered["ddq"][5:40] - data["ddq"][5:40])))
        passed = (report["valid_ranges"] == expected and not data["accepted"].any()
                  and report["intake_candidate"] == (kind == "short")
                  and not report["identification_candidate"] and delta <= 1e-10
                  and (kind in report["excluded"] or kind in report["warnings"])
                  and np.isnan(data["ddq"][~data["valid"]]).all())
        checks[kind] = {"passed": bool(passed), "boundary_change": delta,
                        "valid_ranges": report["valid_ranges"]}
    return checks


def evaluate(root):
    return {
        "train": [score(root, 2300, noisy) for noisy in (False, True)],
        "evaluation": [score(root, seed, noisy) for seed in (2301, 2302) for noisy in (False, True)],
        "boundaries": boundaries(root), "names": log_intake.model.NAMES, "rmse_unit": "rad/s^2",
        "code_sha256": {f: digest(loop.ROOT / f) for f in
                        ("acceleration_study.py", "log_acceleration.py", "acceleration.py",
                         "log_intake_study.py")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true", help="save one synthetic intake directory")
    args = parser.parse_args()
    if args.example:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "motion"
            write_example(source, *session(2300, True)[:2])
            folder, _ = log_intake.save(source, loop.ROOT / "runs")
        print(folder)
        return 0
    start = time.monotonic()
    signal.alarm(180)
    with tempfile.TemporaryDirectory() as tmp:
        results = evaluate(Path(tmp))
    elapsed = time.monotonic() - start
    cases = results["train"] + results["evaluation"] + list(results["boundaries"].values())
    report = {"results": results, "results_sha256": loop.fingerprint(results),
              "elapsed_s": elapsed, "passed": elapsed <= 180 and all(c["passed"] for c in cases)}
    root = loop.ROOT / "scoring"
    if root.is_symlink():
        raise ValueError("invalid_output_root")
    out = root / ("acceleration-" + uuid4().hex)
    out.mkdir(parents=True, mode=0o700)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(out / "report.json")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
