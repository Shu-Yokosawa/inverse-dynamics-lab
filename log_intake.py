"""Read a local OpenArm session without changing its original files."""

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np

import experiment_loop as loop
import log_samples
import openarm_model as model
from trial_record import digest


SCHEMA = "openarm-log-v1"
ATOL = 1e-10
TORQUE_UNITS = {"N*m": 1., "mN*m": 0.001}
# The order here, independent of JSON object order, defines the CSV columns.
SIGNALS = {
    "q": ("joint_encoder", {"rad": 1., "deg": np.pi / 180}),
    "dq": ("joint_velocity", {"rad/s": 1., "deg/s": np.pi / 180}),
    "joint_torque": ("joint_sensor", TORQUE_UNITS),
    "motor_current": ("motor_sensor", {"A": 1., "mA": 0.001}),
    "torque_command": ("joint_command", TORQUE_UNITS),
}
UNITS = {"q": "rad", "dq": "rad/s", "tau": "N*m", "uncalibrated_torque": "N*m",
         "motor_current": "A", "torque_command": "N*m", "time": "s", "time_ns": "ns",
         "received_ns": "ns"}


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate_metadata_key")
    return obj


def _fields(obj, keys, code):
    if not isinstance(obj, dict) or set(obj) != set(keys):
        raise ValueError(code)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _label(value):
    return isinstance(value, str) and bool(value.strip())


def validate(meta):
    _fields(meta, ("schema", "model_revision", "kind", "session_id", "control_mode", "clock",
                   "joints", "signals"), "invalid_metadata")
    if meta["schema"] != SCHEMA or meta["model_revision"] != model.REVISIONS["corrected"]:
        raise ValueError("model_mismatch")
    if (meta["kind"] not in ("synthetic", "recorded")
            or not all(_label(meta[k]) for k in ("session_id", "control_mode"))):
        raise ValueError("invalid_session")
    clock = meta["clock"]
    _fields(clock, ("id", "unit", "period_ns", "synchronized", "received"), "invalid_clock")
    if (not _label(clock["id"]) or not isinstance(clock["unit"], str)
            or type(clock["synchronized"]) is not bool or type(clock["received"]) is not bool):
        raise ValueError("invalid_clock")
    joints = meta["joints"]
    if not isinstance(joints, list) or len(joints) != 14:
        raise ValueError("joint_layout")
    for i, joint in enumerate(joints):
        _fields(joint, ("name", "side", "direction", "zero_rad"), "joint_layout")
        if joint["name"] != model.NAMES[i] or joint["side"] != model.SIDES[i // 7]:
            raise ValueError("joint_layout")
        if (type(joint["direction"]) is not int or joint["direction"] not in (-1, 1)
                or not _number(joint["zero_rad"])):
            raise ValueError("joint_transform")
    signals = meta["signals"]
    if not isinstance(signals, dict) or "q" not in signals or not signals.keys() <= SIGNALS.keys():
        raise ValueError("invalid_signals")
    for key, spec in signals.items():
        expected, units = SIGNALS[key]
        calibrated = key == "joint_torque" and isinstance(spec, dict) and "calibration" in spec
        fields = {"unit", "source", "calibration"} if calibrated else {"unit", "source"}
        _fields(spec, fields, "invalid_signal_fields")
        if spec["source"] != expected:
            raise ValueError("source_mismatch")
        if not isinstance(spec["unit"], str) or spec["unit"] not in units:
            raise ValueError("unit_mismatch")
        if calibrated:
            cal = spec["calibration"]
            _fields(cal, ("reference", "scale", "bias_Nm"), "invalid_calibration")
            for values in (cal["scale"], cal["bias_Nm"]):
                if not isinstance(values, list) or len(values) != 14 or not all(map(_number, values)):
                    raise ValueError("invalid_calibration")
            if not _label(cal["reference"]) or min(cal["scale"]) <= 0:
                raise ValueError("invalid_calibration")


def normalize(meta, raw):
    validate(meta)
    clock, signals = meta["clock"], meta["signals"]
    keys = [key for key in SIGNALS if key in signals]
    arrays = log_samples.parse(raw, model.NAMES, keys, clock["unit"], clock["period_ns"],
                               clock["received"])
    direction = np.array([j["direction"] for j in meta["joints"]])
    zero = np.array([j["zero_rad"] for j in meta["joints"]], dtype=float)
    with np.errstate(over="raise", invalid="raise"):
        for key in keys:
            values = arrays.pop(key) * SIGNALS[key][1][signals[key]["unit"]]
            if key == "q":
                values -= zero
            if key == "joint_torque":
                cal = signals[key].get("calibration")
                if cal is not None:
                    values = (values - np.asarray(cal["bias_Nm"], dtype=float)) * np.asarray(
                        cal["scale"], dtype=float)
                key = "tau" if cal is not None else "uncalibrated_torque"
            # Motor-side polarity is not a joint-side direction.
            arrays[key] = values if key == "motor_current" else direction * values
    arrays["names"] = np.asarray(model.NAMES)
    return arrays


def limit_masks(arrays, urdf):
    """Per-sample checks shared by intake and downstream segmentation."""
    root = ET.fromstring(urdf)
    limits = [root.find(f"joint[@name='{name}']/limit") for name in model.NAMES]
    lo, hi, velocity, effort = np.array([[float(row.get(k)) for k in
                                         ("lower", "upper", "velocity", "effort")] for row in limits]).T
    q = arrays["q"]
    masks = {"position_limit": (q < lo - ATOL) | (q > hi + ATOL)}
    if "dq" in arrays:
        masks["velocity_limit"] = np.abs(arrays["dq"]) > velocity + ATOL
    for k in ("tau", "torque_command"):
        if k in arrays:
            masks[k + "_limit"] = np.abs(arrays[k]) >= effort - ATOL
    return masks


def assess(meta, arrays, urdf):
    flags = []
    missing = {}
    counts = {}
    if not meta["clock"]["synchronized"]:
        flags.append("sync_unverified")
    if "uncalibrated_torque" in arrays:
        flags.append("uncalibrated_torque")
    if arrays["jitter"].any():
        flags.append("period_deviation")
    if arrays["segment"][-1]:
        flags.append("time_gap")
    for k, v in arrays.items():
        if k in UNITS and v.ndim == 2 and np.isnan(v).any():
            missing[k] = np.isnan(v).sum(axis=0).tolist()
            flags.append("missing_" + k)

    for key, mask in limit_masks(arrays, urdf).items():
        if mask.any():
            counts[key] = mask.sum(axis=0).tolist()
            flags.append(key)

    absent = [name for name in ("dq", "tau") if name not in arrays]
    blockers = [code for code in flags if code not in ("missing_motor_current", "missing_torque_command")]
    return {
        "kind": meta["kind"], "samples": len(arrays["q"]), "segments": int(arrays["segment"][-1]) + 1,
        "period_deviations": int(arrays["jitter"].sum()), "duration_s": float(arrays["time"][-1]),
        "units": {k: UNITS[k] for k in arrays if k in UNITS},
        "missing_by_axis": missing, "limits_by_axis": counts, "warnings": flags,
        "missing_for_identification": absent, "identification_candidate": not (absent or blockers),
    }


def inspect(directory):
    """Return a summary and arrays. Hash exactly the two byte streams that were parsed."""
    report, arrays, _, _ = inspect_source(directory)
    return report, arrays


def inspect_source(directory):
    """Also expose the matching metadata and CSV snapshot for calibration diagnostics."""
    try:
        inputs = {k: loop.read_regular(directory, k) for k in ("metadata.json", "samples.csv")}
        meta = json.loads(inputs["metadata.json"].decode("utf-8"), object_pairs_hook=_unique)
        arrays = normalize(meta, inputs["samples.csv"])
    except (OSError, loop.Stop):
        raise ValueError("unreadable_input") from None
    except (json.JSONDecodeError, UnicodeError, RecursionError):
        raise ValueError("invalid_metadata") from None
    except (OverflowError, FloatingPointError):
        raise ValueError("numeric_overflow") from None
    urdf = model.prepare()
    report = assess(meta, arrays, urdf)
    report["input_sha256"] = {k: sha256(v).hexdigest() for k, v in inputs.items()}
    report["transform"] = {
        "schema": SCHEMA, "model_sha256": sha256(urdf).hexdigest(),
        "metadata_sha256": report["input_sha256"]["metadata.json"],
        "python": sys.version.split()[0], "numpy": np.__version__,
        "code_sha256": {f: digest(loop.ROOT / f) for f in
                        ("log_intake.py", "log_samples.py", "openarm_model.py", "experiment_loop.py")},
    }
    report["transform_sha256"] = loop.fingerprint(report["transform"])
    return report, arrays, meta, inputs["samples.csv"]


def save(directory, root):
    report, arrays = inspect(directory)
    if root.is_symlink():
        raise ValueError("invalid_output_root")
    out = root / ("intake-" + uuid4().hex)
    out.mkdir(parents=True, mode=0o700)
    np.savez(out / "observations.npz", **arrays)
    report["observations_sha256"] = digest(out / "observations.npz")
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return out, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory with metadata.json and samples.csv")
    args = parser.parse_args()
    try:
        out, report = save(args.directory, loop.ROOT / "runs")
    except ValueError as error:
        print("rejected", error, file=sys.stderr)
        return 1
    except OSError:
        print("output_error", file=sys.stderr)
        return 1
    print(out.relative_to(loop.ROOT) / "report.json")
    print(json.dumps({k: report[k] for k in ("kind", "samples", "segments", "warnings", "units",
                                              "missing_for_identification", "identification_candidate")}))
    return 0 if report["identification_candidate"] else 2


if __name__ == "__main__":
    sys.exit(main())
