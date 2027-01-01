"""Run, replay or compare G1 trials without a display."""

import argparse
import json
import multiprocessing
import platform
import subprocess
import sys
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np

import g1_model
import trial_record as record


ROOT = Path(__file__).resolve().parent


def git(*args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def provenance():
    status = git("status", "--porcelain")
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("mujoco", "numpy")},
        "sha256": {name: record.digest(ROOT / name) for name in
                   ("lab.py", "g1_model.py", "g1_trial.py", "trial_record.py", "uv.lock")},
    }


def _worker(urdf, cfg, directory):
    try:
        from g1_trial import simulate

        np.savez(directory / "observations.npz", **simulate(urdf, cfg))
    except Exception as exc:
        (directory / "error.txt").write_text(f"{type(exc).__name__}: {exc}")
        raise SystemExit(1) from exc


def simulate_with_timeout(urdf, cfg, directory):
    # Bound native simulation calls too, even if a step never returns to Python.
    worker = multiprocessing.get_context("spawn").Process(target=_worker, args=(urdf, cfg, directory))
    worker.start()
    try:
        worker.join(cfg["timeout_s"])
        if worker.is_alive():
            raise TimeoutError(f"simulation exceeded {cfg['timeout_s']} s")
        if worker.exitcode:
            error = directory / "error.txt"
            message = error.read_text() if error.exists() else f"worker exited {worker.exitcode}"
            raise RuntimeError(message)
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join()
        worker.close()


def run(source, runs_dir, *, replay=False):
    start = datetime.now(UTC)
    clock = monotonic()
    run_id = start.strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:10]
    directory = runs_dir / run_id
    directory.mkdir(parents=True)
    manifest = {"id": run_id, "started_utc": start.isoformat(), "reason": "failed"}
    try:
        manifest.update(provenance())
        if replay:
            manifest["replay_of"] = source.name
        config_file = directory / "config.json"
        config_file.write_bytes((source / "config.json" if replay else source).read_bytes())
        manifest["sha256"]["config.json"] = record.digest(config_file)
        cfg = record.read_config(config_file)
        manifest["seed"] = cfg["seed"]
        if replay:
            reference = record.load_run(source)
        urdf = g1_model.prepare()
        manifest["sha256"]["urdf"] = sha256(urdf).hexdigest()
        if replay and reference[0]["sha256"]["urdf"] != manifest["sha256"]["urdf"]:
            raise ValueError("model hash mismatch")

        simulate_with_timeout(urdf, cfg, directory)
        arrays = record.observations(directory, cfg)
        manifest["sha256"]["observations.npz"] = record.digest(directory / "observations.npz")
        manifest["samples"] = len(arrays["time"])
        if replay:
            comparison = record.compare(reference, (manifest, cfg, arrays))
            manifest["comparison"] = comparison
            if not comparison["passed"]:
                raise ValueError("replay exceeded error tolerance")
        manifest["reason"] = "completed"
    except Exception as exc:
        if isinstance(exc, TimeoutError):
            manifest["reason"] = "timeout"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        print(manifest["error"], file=sys.stderr)
    finally:
        manifest["elapsed_s"] = monotonic() - clock
        manifest["finished_utc"] = datetime.now(UTC).isoformat()
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        print(directory)
    return 0 if manifest["reason"] == "completed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action, source in (("run", "CONFIG"), ("replay", "RUN_DIR")):
        command = commands.add_parser(action)
        command.add_argument("source", type=Path, metavar=source)
        command.add_argument("--runs-dir", type=Path, default=Path("runs"))
    compare = commands.add_parser("compare")
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.command == "compare":
        try:
            result = record.compare(record.load_run(args.reference), record.load_run(args.candidate))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["passed"] else 1
    return run(args.source, args.runs_dir, replay=args.command == "replay")


if __name__ == "__main__":
    raise SystemExit(main())
