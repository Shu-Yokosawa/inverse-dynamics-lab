"""Extract offline acceleration estimates from a saved OpenArm intake directory."""

import argparse
import io
import json
import sys
from hashlib import sha256
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np

import acceleration
import experiment_loop as loop
import log_intake as intake
import openarm_model as model
from trial_record import digest


def validate(report, arrays, urdf):
    transform = report["transform"]
    inputs = report["input_sha256"]
    if (transform["schema"] != intake.SCHEMA
            or loop.fingerprint(transform) != report["transform_sha256"]
            or transform["model_sha256"] != sha256(urdf).hexdigest()
            or set(inputs) != {"metadata.json", "samples.csv"}
            or any(len(bytes.fromhex(h)) != 32 for h in inputs.values())
            or transform["metadata_sha256"] != inputs["metadata.json"]):
        raise ValueError("invalid_transform")
    if (arrays["names"].tolist() != model.NAMES
            or report["kind"] not in ("synthetic", "recorded")
            or type(report["identification_candidate"]) is not bool
            or "tau" in arrays and "uncalibrated_torque" in arrays):
        raise ValueError("invalid_session")
    ns = arrays["time_ns"]
    n = len(ns)
    if (n < 2 or ns.shape != (n,) or ns.dtype != np.int64 or ns[0] < 0
            or np.any(ns[1:] <= ns[:-1])
            or not np.array_equal(arrays["time"], (ns - ns[0]) / 1e9)):
        raise ValueError("invalid_time")
    seg, jitter = arrays["segment"], arrays["jitter"]
    if (seg.shape != (n,) or seg.dtype != np.int64 or seg[0] != 0
            or jitter.shape != (n,) or jitter.dtype != np.bool_ or jitter[0]
            or not np.isin(np.diff(seg), [0, 1]).all()
            or np.any((np.diff(seg) != 0) & ~jitter[1:])):
        raise ValueError("invalid_boundaries")
    if "received_ns" in arrays:
        rx = arrays["received_ns"]
        if rx.shape != (n,) or rx.dtype != np.int64 or np.any(rx < ns):
            raise ValueError("invalid_arrival")
    for key in arrays.keys() - {"names", "segment", "jitter", "time_ns", "time", "received_ns"}:
        v = arrays[key]
        if (key not in intake.UNITS or v.shape != (n, 14) or v.dtype != np.float64
                or np.isinf(v).any()):
            raise ValueError("invalid_signal")
    if not np.isfinite(arrays["q"]).all():
        raise ValueError("missing_q")
    # A report can impose a stricter hold, but cannot override a failed check.
    meta = {"kind": report["kind"], "clock": {"synchronized": "sync_unverified" not in report["warnings"]}}
    expected = intake.assess(meta, arrays, urdf)
    if not report["identification_candidate"]:
        expected["identification_candidate"] = False
    if any(report[k] != v for k, v in expected.items()):
        raise ValueError("inconsistent_report")


def load(directory, urdf):
    try:
        raw = loop.read_regular(directory, "report.json")
        report = json.loads(raw, object_pairs_hook=intake._unique)
        data = loop.read_regular(directory, "observations.npz")
        if sha256(data).hexdigest() != report["observations_sha256"]:
            raise ValueError("observation_mismatch")
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            arrays = {k: archive[k] for k in archive.files}
        validate(report, arrays, urdf)
    except (loop.Stop, OSError, BadZipFile, EOFError, KeyError, TypeError, IndexError,
            ValueError, OverflowError, RecursionError):
        raise ValueError("invalid_intake") from None
    return report, arrays, sha256(raw).hexdigest()


def ranges(mask):
    """Half-open runs of true rows in source coordinates."""
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2).tolist()


def process(report, arrays, urdf):
    n = len(arrays["time_ns"])
    exclusions = {k: v.any(axis=1) for k, v in intake.limit_masks(arrays, urdf).items()}
    for key in ("dq", "tau"):
        exclusions["missing_" + key] = (np.isnan(arrays[key]).any(axis=1) if key in arrays
                                         else np.ones(n, dtype=bool))
    for flag in ("sync_unverified", "uncalibrated_torque"):
        if flag in report["warnings"]:
            exclusions[flag] = np.ones(n, dtype=bool)
    split = arrays["jitter"] | np.r_[False, np.diff(arrays["segment"]) != 0]
    usable = ~np.logical_or.reduce(list(exclusions.values()))
    if usable.any():
        ddq, reasons = acceleration.estimate(arrays["time_ns"], arrays["dq"], usable, split)
    else:
        ddq, reasons = np.full((n, 14), np.nan), np.full(n, "excluded")
    valid = reasons == "valid"
    accepted = valid & report["identification_candidate"]
    for key in ("short", "edge", "ill_conditioned"):
        exclusions[key] = reasons == key
    summary = {
        "kind": report["kind"], "samples": n, "units": {**report["units"], "ddq": "rad/s^2"},
        "intake_candidate": report["identification_candidate"], "warnings": report["warnings"],
        "missing_for_identification": report["missing_for_identification"],
        "identification_candidate": bool(accepted.any()),
        "split_before": np.flatnonzero(split).tolist(),
        "excluded": {k: ranges(v) for k, v in exclusions.items() if v.any()},
        "valid_ranges": ranges(valid), "accepted_ranges": ranges(accepted),
        "valid_count": int(valid.sum()), "accepted_count": int(accepted.sum()),
        "valid_fraction": float(valid.mean()),
    }
    return summary, dict(arrays, ddq=ddq, valid=valid, accepted=accepted, reason=reasons)


def save(directory, root):
    urdf = model.prepare()
    report, arrays, source_hash = load(directory, urdf)
    summary, results = process(report, arrays, urdf)
    summary["source"] = {k: report[k] for k in ("input_sha256", "transform_sha256",
                                               "observations_sha256")}
    summary["source"]["report_sha256"] = source_hash
    transform = {
        "method": "local_cubic_11", "numpy": np.__version__, "python": sys.version.split()[0],
        "source": summary["source"],
        "code_sha256": {f: digest(loop.ROOT / f) for f in
                        ("log_acceleration.py", "acceleration.py", "log_intake.py")},
    }
    summary.update(transform=transform, transform_sha256=loop.fingerprint(transform))
    if root.is_symlink():
        raise ValueError("invalid_output_root")
    out = root / ("acceleration-" + uuid4().hex)
    out.mkdir(parents=True, mode=0o700)
    np.savez(out / "acceleration.npz", **results)
    summary["acceleration_sha256"] = digest(out / "acceleration.npz")
    (out / "report.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return out, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="local intake directory")
    args = parser.parse_args()
    try:
        out, report = save(args.directory, loop.ROOT / "runs")
    except (ValueError, OSError):
        print("acceleration_processing_failed", file=sys.stderr)
        return 1
    print(out.relative_to(loop.ROOT) / "report.json")
    print(json.dumps({k: report[k] for k in ("samples", "valid_count", "accepted_count",
                                              "identification_candidate")}))
    return 0 if report["identification_candidate"] else 2


if __name__ == "__main__":
    sys.exit(main())
