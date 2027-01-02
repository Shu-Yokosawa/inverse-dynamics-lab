"""Evaluate OpenArm intake on generated sessions only, or write a synthetic example."""

import argparse
import csv
import json
import signal
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import numpy as np

import experiment_loop as loop
import log_intake as intake
import openarm_model as model
from trial_record import digest


def example(signals=tuple(intake.SIGNALS)):
    axis = np.arange(14)
    direction = 1 - 2 * (axis % 2)
    zero = (axis + 1) / 100
    scale, bias = 0.95 + axis / 100, axis / 50 - 0.1
    specs = {
        "q": {"source": "joint_encoder", "unit": "deg"},
        "dq": {"source": "joint_velocity", "unit": "deg/s"},
        "joint_torque": {"source": "joint_sensor", "unit": "mN*m",
                         "calibration": {"reference": "synthetic-only", "scale": scale.tolist(),
                                         "bias_Nm": bias.tolist()}},
        "motor_current": {"source": "motor_sensor", "unit": "mA"},
        "torque_command": {"source": "joint_command", "unit": "mN*m"},
    }
    meta = {
        "schema": intake.SCHEMA, "model_revision": model.REVISIONS["corrected"],
        "kind": "synthetic", "session_id": "example", "control_mode": "torque",
        "clock": {"id": "example-clock", "unit": "ns", "period_ns": 2000000,
                  "synchronized": True, "received": True},
        "joints": [{"name": name, "side": model.SIDES[i // 7], "direction": int(direction[i]),
                    "zero_rad": float(zero[i])} for i, name in enumerate(model.NAMES)],
        "signals": {s: specs[s] for s in signals},
    }
    ns = 1700000000000000000 + np.arange(8) * 2000000
    t = np.arange(8) * .002
    q0 = np.array([-1, -1.3, 0, 1, 0, 0, 0, 1, 1.3, 0, 1, 0, 0, 0])
    dq = np.tile((axis + 1) / 30, (len(t), 1))
    q = q0 + t[:, None] * dq
    tau = axis / 5 - 1 + t[:, None]
    current, command = tau / 3, tau + .25
    expected = {"time": t, "time_ns": ns, "received_ns": ns + 135001, "q": q, "dq": dq,
                "tau": tau, "motor_current": current, "torque_command": command}
    sensors = {"q": np.rad2deg(direction * q + zero), "dq": np.rad2deg(direction * dq),
               "joint_torque": (direction * tau / scale + bias) * 1000,
               "motor_current": current * 1000, "torque_command": direction * command * 1000}
    rows = [["time", "received"] + [f"{s}:{name}" for s in signals for name in model.NAMES]]
    for i, stamp in enumerate(ns):
        rows.append([str(stamp), str(stamp + 135001)] +
                    [str(v) for s in signals for v in sensors[s][i]])
    return meta, rows, expected


def write_example(folder, meta, rows):
    folder.mkdir(mode=0o700, parents=True)
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (folder / "samples.csv").open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)


def cases():
    # Expected rejection code or exact warning set, plus missing identification signals.
    for code, key, value in (
        ("duplicate_time", 0, "1700000000000000000"),
        ("reversed_time", 0, "1699999999999999999"),
        ("missing_q", 2, ""), ("invalid_number", 16, "NaN"),
        ("received_before_time", 1, "0"),
    ):
        meta, rows, _ = example()
        rows[2][key] = value
        yield code, meta, rows, code, []
    for code, path, value in (
        ("joint_layout", ("joints", 0, "side"), "right"),
        ("unit_mismatch", ("signals", "q", "unit"), "rpm"),
        ("source_mismatch", ("signals", "joint_torque", "source"), "joint_command"),
        ("invalid_calibration", ("signals", "joint_torque", "calibration", "scale"), []),
        ("model_mismatch", ("model_revision",), "unknown"),
    ):
        meta, rows, _ = example()
        field = meta
        for key in path[:-1]:
            field = field[key]
        field[path[-1]] = value
        yield code, meta, rows, code, []
    meta, rows, _ = example()
    rows[0][2], rows[0][9] = rows[0][9], rows[0][2]
    yield "swapped_columns", meta, rows, "header_mismatch", []
    meta, rows, _ = example()
    del meta["control_mode"]
    yield "missing_metadata", meta, rows, "invalid_metadata", []

    for code, column, value in (
        ("missing_dq", 16, ""), ("missing_tau", 30, ""), ("position_limit", 2, "360"),
        ("velocity_limit", 16, "3600"), ("torque_command_limit", 58, "40000"),
        ("tau_limit", 30, "50000"),
    ):
        meta, rows, _ = example()
        rows[1][column] = value
        yield code, meta, rows, [code], []
    meta, rows, _ = example()
    rows[-1][0] = str(int(rows[-1][0]) - 200001)
    yield "jitter", meta, rows, ["period_deviation"], []
    meta, rows, _ = example()
    del rows[3]
    yield "gap", meta, rows, ["period_deviation", "time_gap"], []
    meta, rows, _ = example()
    meta["clock"]["synchronized"] = False
    yield "clock", meta, rows, ["sync_unverified"], []
    meta, rows, _ = example()
    del meta["signals"]["joint_torque"]["calibration"]
    yield "sensor", meta, rows, ["uncalibrated_torque"], ["tau"]
    meta, rows, _ = example(("q", "dq", "motor_current", "torque_command"))
    yield "no_sensor", meta, rows, [], ["tau"]


def evaluate(root):
    meta, rows, expected = example()
    source = root / "positive"
    write_example(source, meta, rows)
    original = {p.name: digest(p) for p in source.iterdir()}
    out, first = intake.save(source, root)
    _, second = intake.save(source, root)
    with np.load(out / "observations.npz", allow_pickle=False) as data:
        errors = {k: float(np.max(np.abs(data[k] - values))) for k, values in expected.items()}
    checks = {
        "positive": first["identification_candidate"] and not first["warnings"],
        "accuracy": max(errors.values()) <= intake.ATOL,
        "unchanged": original == first["input_sha256"] == {p.name: digest(p) for p in source.iterdir()},
        "repeat": first == second,
    }
    for name, meta, rows, expected_result, absent in cases():
        folder = root / name
        write_example(folder, meta, rows)
        try:
            report, arrays = intake.inspect(folder)
        except ValueError as error:
            checks[name] = str(error) == expected_result
        else:
            checks[name] = (report["warnings"] == expected_result
                            and not report["identification_candidate"]
                            and report["missing_for_identification"] == absent
                            and all(k not in arrays for k in absent)
                            and report["segments"] == (2 if name == "gap" else 1))
    return {"checks": checks, "max_abs_error": errors, "positive": first,
            "study_sha256": digest(Path(__file__))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", action="store_true")
    args = parser.parse_args()
    if args.example:
        folder = loop.ROOT / "runs" / ("example-" + uuid4().hex)
        if folder.parent.is_symlink():
            raise ValueError("invalid_output_root")
        write_example(folder, *example()[:2])
        print(folder)
        return 0

    start = time.monotonic()
    signal.alarm(180)
    with tempfile.TemporaryDirectory() as tmp:
        results = evaluate(Path(tmp))
    elapsed = time.monotonic() - start
    report = {"results": results, "results_sha256": loop.fingerprint(results),
              "elapsed_s": elapsed, "passed": all(results["checks"].values()) and elapsed <= 180}
    out = loop.ROOT / "scoring" / ("intake-" + uuid4().hex)
    out.mkdir(parents=True, mode=0o700)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(out / "report.json")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
