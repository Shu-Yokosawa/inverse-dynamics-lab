"""Compare a fixed calibration with independent, pre-paired offline references."""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np

import experiment_loop as loop
import log_intake as intake
from calibration_metrics import compare, corrected_ns
from trial_record import digest


SCHEMA = "openarm-calibration-v1"
MATCH = ("kind", "model_revision", "control_mode", "joints", "signals")
NAMES = intake.model.NAMES


def require(condition):
    if not condition:
        raise ValueError("invalid_calibration_evidence")


def timestamp(value):
    require(type(value) is int and 0 <= value < 2**63)
    return value


def validate(record, refs, meta, source, record_hash):
    intake._fields(record, (*MATCH, "schema", "calibration_session_id", "calibration_samples_sha256",
                            "valid_ns", "clock_id", "reference_clock_id", "clock_correction"),
                   "invalid_record")
    intake._fields(refs, ("kind", "session_id", "input_sha256", "calibration_sha256",
                          "reference_id", "clock_id", "points"), "invalid_references")
    require(record["schema"] == SCHEMA and refs["kind"] == meta["kind"])
    require(all(loop.fingerprint(record[k]) == loop.fingerprint(meta[k]) for k in MATCH))
    require(refs["input_sha256"] == source["input_sha256"] and refs["calibration_sha256"] == record_hash)
    require(refs["session_id"] == meta["session_id"] and intake._label(refs["reference_id"]))
    require(intake._label(record["calibration_session_id"])
            and record["calibration_session_id"].strip() != meta["session_id"].strip())
    training = record["calibration_samples_sha256"]
    require(isinstance(training, str) and len(training) == 64 and len(bytes.fromhex(training)) == 32
            and training.lower() != source["input_sha256"]["samples.csv"])
    require(record["clock_id"] == meta["clock"]["id"] and intake._label(refs["clock_id"])
            and record["reference_clock_id"] == refs["clock_id"])
    require(isinstance(record["valid_ns"], list) and len(record["valid_ns"]) == 2)
    start, stop = map(timestamp, record["valid_ns"])
    require(start < stop)
    clock = record["clock_correction"]
    if clock is not None:
        intake._fields(clock, ("anchor_ns", "offset_ns", "drift_ppb"), "invalid_clock_correction")
        timestamp(clock["anchor_ns"])
        require(type(clock["offset_ns"]) is int and type(clock["drift_ppb"]) is int
                and clock["drift_ppb"] > -10**9)
    require(isinstance(refs["points"], list))
    last = last_ref = -1
    for point in refs["points"]:
        require(isinstance(point, dict) and "time_ns" in point and len(point) > 1
                and point.keys() <= {"time_ns", "reference_ns", "q_rad", "tau_Nm"})
        stamp = timestamp(point["time_ns"])
        require(stamp > last)
        last = stamp
        if "reference_ns" in point:
            ref = timestamp(point["reference_ns"])
            require(ref > last_ref)
            last_ref = ref
        for key in ("q_rad", "tau_Nm"):
            if key in point:
                values = point[key]
                require(isinstance(values, dict) and values and values.keys() <= set(NAMES)
                        and all(intake._number(v) for v in values.values()))


def baseline(meta, csv):
    # Retain input units and axis conventions. Remove only the declared corrections.
    uncorrected = deepcopy(meta)
    for joint in uncorrected["joints"]:
        joint["zero_rad"] = 0.
    uncorrected["signals"].get("joint_torque", {}).pop("calibration", None)
    return intake.normalize(uncorrected, csv)


def summarize(record, points, before, after):
    stamps = after["time_ns"]
    start, stop = record["valid_ns"]
    clock = record["clock_correction"]
    pairs = defaultdict(list)
    skipped = Counter()
    matched = 0
    for point in points:
        stamp = point["time_ns"]
        i = int(np.searchsorted(stamps, stamp))
        if i == len(stamps) or stamps[i] != stamp:
            skipped["no_exact_sample"] += 1
            continue
        if not start <= stamp < stop:
            skipped["outside_validity"] += 1
            continue
        matched += 1
        if "reference_ns" in point:
            if clock is None:
                skipped["missing_clock_correction"] += 1
            else:
                ref = point["reference_ns"]
                pairs["clock_ns"].append((stamp - ref, corrected_ns(stamp, **clock) - ref))
        for key, raw, calibrated in (("q_rad", "q", "q"), ("tau_Nm", "uncalibrated_torque", "tau")):
            for name, ref in point.get(key, {}).items():
                j = NAMES.index(name)
                if calibrated not in after:
                    skipped["no_calibrated_torque"] += 1
                elif not math.isfinite(after[calibrated][i, j]):
                    skipped["missing_" + calibrated] += 1
                else:
                    pairs[f"{key}/{name}"].append((float(before[raw][i, j]) - ref,
                                                  float(after[calibrated][i, j]) - ref))
    metrics = {key: compare(*zip(*values)) for key, values in pairs.items()}
    expected = ["clock_ns"] + [f"{k}/{name}" for k in ("q_rad", "tau_Nm") for name in NAMES]
    return {
        "valid_ns": [start, stop], "sample_range": np.searchsorted(stamps, [start, stop]).tolist(),
        "reference_points": len(points), "matched_points": matched, "excluded": dict(skipped),
        "metrics": metrics, "without_comparison": [k for k in expected if k not in metrics],
        "worse_rmse": [k for k, v in metrics.items() if v["worse"]],
    }


def inspect(session, evidence):
    source, after, meta, csv = intake.inspect_source(session)
    hashes = {}
    documents = {}
    for name in ("calibration.json", "references.json"):
        try:
            data = loop.read_regular(evidence, name)
        except FileNotFoundError:
            continue
        hashes[name] = sha256(data).hexdigest()
        documents[name] = json.loads(data.decode(), object_pairs_hook=intake._unique)
    report = {
        "schema": SCHEMA, "kind": source["kind"], "status": "hold",
        "identification_candidate": False, "intake_candidate": source["identification_candidate"],
        "warnings": source["warnings"], "missing_for_identification": source["missing_for_identification"],
        "input_sha256": source["input_sha256"], "transform_sha256": source["transform_sha256"],
        "evidence_sha256": hashes,
        "code_sha256": {f: digest(loop.ROOT / f) for f in ("calibration_check.py", "calibration_metrics.py")},
        "holds": ["independent_review_required"],
    }
    if not source["identification_candidate"]:
        report["holds"].append("intake_hold")
    if len(documents) != 2:
        for name in ("calibration.json", "references.json"):
            if name not in documents:
                report["holds"].append("missing_" + name)
        return report
    record, refs = documents["calibration.json"], documents["references.json"]
    validate(record, refs, meta, source, hashes["calibration.json"])
    report.update(summarize(record, refs["points"], baseline(meta, csv), after))
    if report["without_comparison"]:
        report["holds"].append("incomplete_coverage")
    if report["excluded"]:
        report["holds"].append("excluded_references")
    if report["worse_rmse"]:
        report["holds"].append("worse_rmse")
    return report


def save(session, evidence, root):
    report = inspect(session, evidence)
    require(not root.is_symlink())
    out = root / ("calibration-" + uuid4().hex)
    out.mkdir(parents=True, mode=0o700)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return out, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    try:
        out, report = save(args.session, args.evidence, loop.ROOT / "runs")
    except (ValueError, OSError, loop.Stop, OverflowError, RecursionError):
        print("calibration_check_failed", file=sys.stderr)
        return 1
    print(out.relative_to(loop.ROOT) / "report.json")
    print("hold", *report["holds"])
    return 2


if __name__ == "__main__":
    sys.exit(main())
