"""Compare velocity differentiation methods on the registered #7 observations."""

import argparse
import io
import json
import math
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np

import experiment_loop as loop
from observation_trial import CONDITIONS, FIELDS, METHODS


SECONDS = 600
WORKER = "observation_trial.py"
METRICS = ("torque_Nm", "angle_rad")


def strip_acceleration(data):
    """Build a new archive without ever extracting the acceleration array."""
    buf = io.BytesIO()
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        np.savez(buf, **{name: archive[name] for name in ("time", "q", "dq", "tau")})
    return buf.getvalue()


def stage(files, mode, deadline, payload=b""):
    fit = mode == "fit"
    required = {"identify.py", "observation.py"} if fit else {"score.py"}
    with tempfile.TemporaryDirectory(prefix="g1-observation-") as workspace:
        for name, data in files.items():
            if fit and name.startswith("train/") and name.endswith(".npz"):
                data = strip_acceleration(data)
            elif not fit and name.startswith("validation/"):
                pass
            elif name not in required and name not in loop.COMMON and name != WORKER:
                continue
            target = Path(workspace) / name
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(data)
        proc = subprocess.run(
            [sys.executable, "-E", "-s", "-B", WORKER, mode], cwd=workspace,
            input=payload, stdout=subprocess.PIPE, timeout=loop.remaining(deadline), check=True,
            env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
    loop.remaining(deadline)
    return proc.stdout


def distribution(values):
    if any(value is None for value in values):
        return None
    q1, median, q3 = np.percentile(values, (25, 50, 75))
    return {"median": float(median), "iqr": float(q3 - q1) if len(values) > 1 else None,
            "min": min(values), "max": max(values)}


def summarize(rows):
    for row in rows:
        cases = row["scores"]
        status = max((case["status"] for case in cases.values()), key=tuple(loop.EXIT_CODES).index)
        row["mean"] = loop.metrics({"cases": cases, "status": status})

    summary = {}
    for condition in CONDITIONS:
        group = summary[condition] = {}
        paired = {}
        for method in METHODS:
            trials = [r for r in rows if r["condition"] == condition and r["method"] == method]
            paired[method] = {r["seed"]: r["mean"]["torque_Nm"] for r in trials}
            cases = [case for r in trials for case in r["scores"].values()]
            stats = group[method] = {
                "runs": len(trials),
                "statuses": {s: sum(c["status"] == s for c in cases) for s in loop.EXIT_CODES},
                "invalid_angle_cases": sum("invalid_windows" in c["angle_rad"] for c in cases),
                "parameters": {
                    case: {key: distribution([r["estimates"][case][key] for r in trials])
                           for key in FIELDS} for case in loop.CASES
                },
            }
            for key in METRICS:
                stats[key] = distribution([r["mean"][key] for r in trials])
                baseline = summary["clean"][method][key]
                if stats[key] is not None and baseline is not None:
                    stats[key]["change_from_clean"] = stats[key]["median"] - baseline["median"]
        group["savgol_wins"] = sum(v < paired["central"][seed] for seed, v in paired["savgol"].items())
    return summary


def eligible(summary):
    """Pre-registered screening rule for the small dataset only."""
    for key in METRICS:
        a, b = (summary["clean"][m][key] for m in METHODS)
        if a is None or b is None or b["median"] - a["median"] > 1e-10:
            return False
    for condition in ("noise_001", "noise_005"):
        group = summary[condition]
        a, b = (group[m]["torque_Nm"]["median"] for m in METHODS)
        if a <= 0 or b > 0.9 * a or group["savgol_wins"] < 8:
            return False
    for condition in ("clean", "noise_001", "noise_005"):
        a, b = (summary[condition][m] for m in METHODS)
        if (b["statuses"]["held"] > a["statuses"]["held"]
                or b["invalid_angle_cases"] > a["invalid_angle_cases"]):
            return False
    return True


def run(alias):
    start = time.monotonic()
    started = datetime.now(UTC)
    raw = loop.read_regular(loop.ROOT, loop.LOCK)
    if sha256(raw).hexdigest() != loop.LOCK_SHA256:
        raise loop.Stop("lock_changed")
    lock = json.loads(raw)
    files = loop.snapshot(loop.ROOT, alias, lock)
    for name in (WORKER, "observation.py"):
        files[name] = loop.read_regular(loop.ROOT, name)
    hashes = {name: sha256(data).hexdigest() for name, data in files.items() if name.endswith(".py")}
    for name in ("experiment_loop.py", "observation_study.py"):
        hashes[name] = sha256(loop.read_regular(loop.ROOT, name)).hexdigest()

    fitted = stage(files, "fit", start + SECONDS)
    rows = json.loads(stage(files, "evaluate", start + SECONDS, fitted),
                      object_pairs_hook=loop.unique_keys)
    summary = summarize(rows)
    report = {
        "issue": 7, "dataset": alias, "inputs": lock["datasets"][alias],
        "lock_sha256": loop.LOCK_SHA256, "code_sha256": hashes,
        "started_utc": started.isoformat(), "python": sys.version.split()[0],
        "packages": {k: version(k) for k in ("mujoco", "pin", "numpy", "scipy")},
        "rows": rows, "results_sha256": loop.fingerprint(rows), "summary": summary,
        "noise_candidate": eligible(summary) if alias == "small" else None,
        "elapsed_s": time.monotonic() - start,
    }
    payload = json.dumps(report, indent=2, allow_nan=False)
    loop.remaining(start + SECONDS)
    folder = loop.ROOT / "runs" / ("observations-" + uuid4().hex[:12])
    if folder.parent.is_symlink():
        raise loop.Stop("forbidden_input")
    folder.mkdir()
    path = folder / "report.json"
    path.write_text(payload + "\n")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("standard", "small"))
    try:
        print(run(parser.parse_args().dataset))
    except (loop.Stop, subprocess.SubprocessError, OSError, ValueError) as error:
        parser.exit(1, f"study aborted: {error}\n")
