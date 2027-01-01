"""Bounded, validation-only loop for the approved Issue #6 experiment."""

import argparse
import errno
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4


ROOT = Path(__file__).resolve().parent
PLAN = ("both", "slow", "fast")
MAX_TRIALS = 3
PATIENCE = 2
SECONDS = 120
EPSILON = 1e-10
CASES = tuple(f"case_{i}" for i in range(4))
COMMON = ("loop_trial.py", "m1_data.py", "g1_model.py", "excitation.py", "trial_record.py",
          "models/g1/model.json", "models/g1/LICENSE", "models/g1/right_arm.csv",
          "models/g1/g1_29dof_mode_11.urdf")
FILES = (*COMMON, "uv.lock", "score.py", "identify.py")
LOCK = "experiments/loop-lock.json"
LOCK_SHA256 = "9be298c134bfd2bfc4922e7a7e33c2301cd4df381f099d87c6eec5280fa27772"
EXIT_CODES = {"passed": 0, "held": 2, "failed": 1}


class Stop(Exception):
    """A pre-registered stop condition. Never advance the recommendation on error."""


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise Stop("duplicate_key")
    return result


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise Stop("timeout")
    return seconds


def metrics(result):
    """Do not average only the successful windows of a held experiment."""
    cases = result["cases"]
    if set(cases) != set(CASES):
        raise Stop("incomplete_scores")
    statuses = [case["status"] for case in cases.values()]
    if result["status"] != max(statuses, key=("passed", "held", "failed").index):
        raise Stop("inconsistent_status")
    means = {}
    for metric in ("torque_Nm", "angle_rad"):
        rows = [case[metric] for case in cases.values()]
        if result["status"] == "passed" and any(row["passed"] is not True for row in rows):
            raise Stop("inconsistent_status")
        if any("invalid_windows" in row for row in rows):
            if result["status"] == "passed":
                raise Stop("inconsistent_status")
            means[metric] = None
            continue
        values = [row["candidate"]["all"] for row in rows]
        if not all(math.isfinite(x) and x >= 0 for x in values):
            raise Stop("invalid_metric")
        means[metric] = math.fsum(values) / len(values)
    return means


def improves(trial, best):
    if trial["status"] != "passed" or best["status"] != "passed":
        return False
    old, new = best["mean"], trial["mean"]
    return (old["torque_Nm"] - new["torque_Nm"] > EPSILON
            and new["angle_rad"] - old["angle_rad"] <= EPSILON)


def iterate(run_once, report, deadline):
    """Each selection is repeated from scratch before the next decision."""
    best = None
    stale = 0
    for selection in PLAN:
        remaining(deadline)
        if len(report["trials"]) >= MAX_TRIALS:
            break
        trial = {"selection": selection, "decision": "pending"}
        report["trials"].append(trial)
        first = run_once(selection, deadline)
        trial["result_sha256"] = fingerprint(first)
        trial["mean"] = metrics(first)
        trial["result"] = first
        trial["status"] = first["status"]
        remaining(deadline)
        repeat = run_once(selection, deadline)
        remaining(deadline)
        trial["repeat_sha256"] = fingerprint(repeat)
        if first["selection"] != selection or trial["result_sha256"] != trial["repeat_sha256"]:
            raise Stop("reproduction_mismatch")
        if best is None:
            best = trial
            trial["decision"] = "baseline"
        else:
            baseline = report["trials"][0]
            trial["equivalent_to_baseline"] = None
            if trial["status"] == baseline["status"] == "passed":
                trial["equivalent_to_baseline"] = all(
                    abs(trial["mean"][key] - baseline["mean"][key]) <= EPSILON
                    for key in trial["mean"]
                )
            if improves(trial, best):
                best = trial
                trial["decision"] = "propose"
                stale = 0
            else:
                trial["decision"] = "no_improvement" if trial["status"] == "passed" else trial["status"]
                stale += 1
        if stale >= PATIENCE:
            break
    report["stop_reason"] = "no_improvement" if stale >= PATIENCE else "trial_limit"
    report["recommendation"] = best["selection"] if best["status"] == "passed" else None
    report["status"] = best["status"]


def read_regular(root, relative):
    """Only fixed relative names can enter the copy list. Never follow dataset links."""
    parts = Path(relative).parts
    if not parts or ".." in parts or Path(relative).is_absolute():
        raise Stop("forbidden_input")
    flags = os.O_RDONLY | os.O_NOFOLLOW
    fd = os.open(root, flags | os.O_DIRECTORY)
    try:
        for part in parts[:-1]:
            child = os.open(part, flags | os.O_DIRECTORY, dir_fd=fd)
            os.close(fd)
            fd = child
        with os.fdopen(os.open(parts[-1], flags | os.O_NONBLOCK, dir_fd=fd), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise Stop("forbidden_input")
            return stream.read()
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EISDIR):
            raise Stop("forbidden_input") from exc
        raise
    finally:
        os.close(fd)


def snapshot(root, alias, lock):
    """Verify source bytes before use. Index hashes bind both splits to the same generation."""
    if alias not in lock["datasets"]:
        raise Stop("forbidden_input")
    spec = lock["datasets"][alias]
    files = {}
    for name in FILES:
        data = read_regular(root, name)
        if sha256(data).hexdigest() != lock["files"][name]:
            raise Stop("scorer_changed" if name == "score.py" else "protected_file_changed")
        files[name] = data
    for split, trajectories in (("train", ("slow", "fast")), ("validation", ("medium",))):
        index = f"{split}/index.json"
        directory = f"runs/{spec['id']}"
        data = read_regular(root, f"{directory}/{index}")
        if sha256(data).hexdigest() != spec[split]:
            raise Stop("split_changed")
        files[index] = data
        hashes = json.loads(data)["files_sha256"]
        for case in CASES:
            for name in trajectories:
                key = f"{case}/{name}"
                relative = f"{split}/{key}.npz"
                data = read_regular(root, f"{directory}/{relative}")
                if sha256(data).hexdigest() != hashes[key]:
                    raise Stop("observation_changed")
                files[relative] = data
    return files


def stage(files, mode, selection, deadline, payload=None):
    """Start a fresh interpreter with only the files needed for one role."""
    split, module = ("train", "identify.py") if mode == "fit" else ("validation", "score.py")
    with tempfile.TemporaryDirectory(prefix="g1-loop-") as workspace:
        for name, data in files.items():
            if name in COMMON or name == module or name.startswith(split + "/"):
                target = Path(workspace) / name
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(data)
        proc = subprocess.run(
            [sys.executable, "-E", "-s", "-B", "loop_trial.py", mode, selection],
            input=payload or b"", capture_output=True, cwd=workspace, timeout=remaining(deadline),
            env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
    remaining(deadline)
    if not proc.stdout:
        raise Stop(f"{mode}_error")
    result = json.loads(proc.stdout, object_pairs_hook=unique_keys)
    fingerprint(result)  # Reject NaN/Infinity before logging or forwarding any value.
    expected = 0 if mode == "fit" else EXIT_CODES[result["status"]]
    if proc.returncode != expected or result["selection"] != selection:
        raise Stop("worker_mismatch")
    return result


def run_loop(alias, root=ROOT):
    started = datetime.now(UTC)
    clock = time.monotonic()
    run_id = "loop-" + uuid4().hex[:12]
    output = root / "runs" / run_id
    if output.parent.is_symlink():
        raise Stop("forbidden_input")
    output.mkdir(parents=True)
    report = {
        "id": run_id, "issue": 6, "started_utc": started.isoformat(),
        "dataset": alias if alias in ("standard", "small") else None,
        "plan": PLAN, "limits": {"trials": MAX_TRIALS, "seconds": SECONDS,
                                "patience": PATIENCE, "epsilon": EPSILON},
        "trials": [], "recommendation": None,
    }
    try:
        raw = read_regular(root, LOCK)
        report["lock_sha256"] = sha256(raw).hexdigest()
        if report["lock_sha256"] != LOCK_SHA256:
            raise Stop("lock_changed")
        lock = json.loads(raw)
        report["baseline"] = lock["base"]
        report["runner_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
        report["python"] = sys.version.split()[0]
        report["packages"] = {name: version(name) for name in ("mujoco", "pin", "numpy", "scipy")}
        if alias not in ("standard", "small"):
            raise Stop("forbidden_input")
        report["inputs"] = lock["datasets"][alias]

        def checked_files():
            if read_regular(root, LOCK) != raw:
                raise Stop("lock_changed")
            return snapshot(root, alias, lock)

        def run_once(selection, deadline):
            files = checked_files()
            fit = stage(files, "fit", selection, deadline)
            checked_files()
            result = stage(files, "evaluate", selection, deadline, json.dumps(fit, allow_nan=False).encode())
            checked_files()
            return result

        iterate(run_once, report, clock + SECONDS)
    except (Stop, subprocess.TimeoutExpired, OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        if isinstance(exc, subprocess.TimeoutExpired):
            reason = "timeout"
        elif isinstance(exc, Stop):
            reason = str(exc)
        else:
            reason = f"invalid_run:{type(exc).__name__}"
        report["stop_reason"] = reason
        report["status"] = "failed"
        if report["trials"]:
            report["trials"][-1]["decision"] = "aborted"
    report["elapsed_s"] = time.monotonic() - clock
    report["completed"] = report["stop_reason"] in ("trial_limit", "no_improvement")
    path = output / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", metavar="{standard,small}")
    args = parser.parse_args()
    path, report = run_loop(args.dataset)
    print(path)
    return EXIT_CODES[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
