"""Generate and score the registered G1 elbow friction study (Issue #11)."""

import io
import itertools
import json
import signal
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

import coulomb_score as scoring
import excitation
import experiment_loop as loop
import g1_model
import lab
import pid_dataset
import pid_trial
from observation_study import strip_acceleration
from trial_record import UNITS, digest


SECONDS = 120
SEED = 11007
SOURCES = ("central", "ideal")
WORKER = ("coulomb_trial.py", "coulomb_fit.py", "observation.py", "excitation.py", "g1_model.py")


def cases():
    """Pair all eight combinations within each of three independently drawn sets."""
    rng = np.random.default_rng(SEED)
    items = []
    for repeat in range(3):
        levels = rng.uniform([0.08, 0.04, 0.03], [0.18, 0.12, 0.09])
        for mask in itertools.product((0, 1), repeat=3):
            truth = dict(zip(scoring.FIELDS, (levels * mask).tolist(), strict=True))
            items.append((repeat, truth))
    rng.shuffle(items)
    return {f"case_{i:02d}": value for i, value in enumerate(items)}


def generate(urdf, truth, folder):
    hashes = {}
    for case, (_, params) in truth.items():
        mass, drag, fc = scoring.parameters(params)
        plant = excitation.with_payload(urdf, mass)
        for name in ("slow", "fast", "medium"):
            split = "validation" if name == "medium" else "train"
            ref = pid_dataset.reference(name)
            obs = pid_trial.simulate(plant, urdf, drag, *ref, pid_dataset.DT, coulomb_Nm=fc)
            path = f"{split}/{case}/{name}.npz"
            hashes[path] = pid_dataset.save_trial(folder / split / case, name, obs)
    return hashes


def read_trial(folder, hashes, name):
    raw = loop.read_regular(folder, name)
    if sha256(raw).hexdigest() != hashes[name]:
        raise ValueError("observation hash mismatch")
    return raw


def train(folder, case_ids, hashes, source, deadline):
    if source not in SOURCES:
        raise ValueError("unknown acceleration source")
    with tempfile.TemporaryDirectory(prefix="elbow-fit-") as temporary:
        root = Path(temporary)
        for name in (*WORKER, *(n for n in loop.COMMON if n.startswith("models/"))):
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(loop.read_regular(loop.ROOT, name))
        for case in case_ids:
            (root / "train" / case).mkdir(parents=True)
            for motion in ("slow", "fast"):
                name = f"train/{case}/{motion}.npz"
                data = read_trial(folder, hashes, name)
                (root / name).write_bytes(strip_acceleration(data) if source == "central" else data)
        output = subprocess.run(
            [sys.executable, "-E", "-s", "-B", "coulomb_trial.py", source],
            cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, check=True,
            env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            timeout=loop.remaining(deadline),
        )
    result = json.loads(output.stdout, object_pairs_hook=loop.unique_keys)
    loop.fingerprint(result)
    if set(result) != set(case_ids):
        raise ValueError("unexpected training cases")
    for row in result.values():
        if set(row) != {"two", "three", "diagnostics"}:
            raise ValueError("unexpected fit fields")
        if scoring.parameters(row["two"])[2] != 0:
            raise ValueError("baseline must omit Coulomb friction")
        scoring.parameters(row["three"])
        diagnostics = row["diagnostics"]
        if diagnostics["rank"] != 3 or not 1 <= diagnostics["condition"] <= 100:
            raise ValueError("unidentifiable friction")
    return result


def experiment(folder, report, deadline):
    urdf = g1_model.prepare()
    truth = cases()
    hashes = generate(urdf, truth, folder)
    report["observations"] = hashes
    fits = {source: train(folder, tuple(truth), hashes, source, deadline) for source in SOURCES}
    # Freeze both sets of candidates on disk before opening any held-out trajectory.
    delta = folder / "estimates.json"
    delta.write_text(json.dumps(fits, indent=2, allow_nan=False) + "\n")
    report["estimates_sha256"] = digest(delta)
    frozen = json.loads(delta.read_bytes())
    rows = []
    for case, (repeat, params) in truth.items():
        raw = read_trial(folder, hashes, f"validation/{case}/medium.npz")
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            obs = {key: data[key] for key in UNITS}
        for source in SOURCES:
            loop.remaining(deadline)
            entry = frozen[source][case]
            present = params["coulomb_Nm"] > 0
            row = {"case": case, "repeat": repeat, "source": source, "present": present,
                   "truth": params, "diagnostics": entry["diagnostics"]}
            for mode in ("two", "three"):
                row[mode] = scoring.evaluate(urdf, entry[mode], params, obs)
            row["meets_torque"] = scoring.decision(row["two"], row["three"], present)
            rows.append(row)
    report["rows"] = rows
    report["summary"] = scoring.summarize(rows)
    report["results_sha256"] = loop.fingerprint([hashes, frozen, rows])
    loop.remaining(deadline)


def run():
    start = time.monotonic()
    folder = loop.ROOT / "scoring" / ("coulomb-" + uuid4().hex[:12])
    if folder.parent.is_symlink():
        raise loop.Stop("forbidden_input")
    folder.mkdir(mode=0o700, parents=True)
    report = {"issue": 11, "seed": SEED, "started_utc": datetime.now(UTC).isoformat(),
              "completed": False, **lab.provenance()}
    for name in (*WORKER, "pid_trial.py", "pid_dataset.py", "coulomb_score.py", "coulomb_study.py",
                 "score.py", "experiment_loop.py", "observation_study.py"):
        report["sha256"][name] = digest(loop.ROOT / name)
    report["packages"].update({key: version(key) for key in ("pin", "scipy")})

    def timeout(*_):
        raise TimeoutError("friction study timed out")

    previous = signal.signal(signal.SIGALRM, timeout)
    try:
        signal.alarm(SECONDS)
        experiment(folder, report, start + SECONDS)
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
