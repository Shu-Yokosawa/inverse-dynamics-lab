"""Generate and score the G1 hand payload inertia studies (#13 and #14)."""

import argparse
import io
import json
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

import com_score
import com_study
import experiment_loop as loop
import g1_model
import inertia_score
import lab
import observation
import pid_dataset
import pid_trial
from observation_study import strip_acceleration
from trial_record import digest


SECONDS = 120
WORKER = ("inertia_trial.py", "inertia_fit.py", "com_fit.py", "g1_model.py", "observation.py")
FREQUENCIES = {
    "a": [0.5, 0.8, 0.7, 1.1, 1.6, 1.3, 1.9],
    "b": [0.9, 0.6, 1.2, 0.8, 1.1, 1.8, 1.4],
    "validation": [0.65, 0.95, 0.55, 1.25, 1.45, 1.05, 1.65],
    "alignment": [0.85, 0.55, 1.05, 0.95, 1.75, 1.25, 1.55],
}


def reference(motion):
    """A 0.5 s hold followed by 2 s of independent, zero-initial-speed rotations."""
    dt = pid_dataset.DT
    t = np.maximum(0., np.arange(round(2.5 / dt)) * dt - 0.5)
    center = np.array([0.05, -0.28, 0.1, 0.65, 0.03, 0.05, 0.02])
    amplitude = np.array([0.06, -0.05, 0.08, 0.16, -0.36, 0.28, 0.26])
    if motion == "b":
        amplitude *= [-1, 1, -1, -1, 1, -1, -1]
    omega = 2 * np.pi * np.array(FREQUENCIES[motion])
    phase = np.outer(t, omega)
    return center + amplitude * np.cos(phase), -omega * amplitude * np.sin(phase)


def cases():
    labels = [(mass, shape) for mass in (0.12, 0.18) for shape in ("sphere", "box", "rotated")]
    np.random.default_rng(13001).shuffle(labels)
    return {f"case_{i}": value for i, value in enumerate(labels)}


def plant(urdf, mass, shape):
    """Encode principal moments and inertial-frame RPY independently of the fitted URDF."""
    payload = {"mass_kg": mass, "com_m": [0.08, 0.012, -0.008]}
    sphere = com_score.payload(urdf, payload)
    if shape == "sphere":
        return sphere, np.eye(3) * (0.4 * mass * 0.04**2)
    if shape not in ("box", "rotated"):
        raise ValueError("unknown geometry")
    sides = np.array([0.18, 0.11, 0.055])
    principal = mass * (sides @ sides - sides**2) / 12
    rpy = [0.47, -0.36, 0.68] if shape == "rotated" else [0., 0., 0.]
    root = ET.fromstring(sphere)
    inertial = root.find("link[@name='payload']/inertial")
    inertial.find("origin").set("rpy", " ".join(map(str, rpy)))
    for key, value in zip(("ixx", "iyy", "izz"), principal, strict=True):
        inertial.find("inertia").set(key, str(float(value)))
    rotation = Rotation.from_euler("xyz", rpy).as_matrix()
    return ET.tostring(root), rotation @ np.diag(principal) @ rotation.T


def simulate(model, nominal, motion):
    return pid_trial.simulate(model, nominal, 0., *reference(motion), pid_dataset.DT)


def generate(urdf, labels, folder):
    hashes = {}
    for case, (mass, shape) in labels.items():
        model, _ = plant(urdf, mass, shape)
        directory = folder / "train" / case
        directory.mkdir(parents=True)
        np.savez(directory / "static.npz", q=com_study.POSES,
                 tau=com_study.holding_torque(model, com_study.POSES))
        hashes[f"train/{case}/static.npz"] = digest(directory / "static.npz")
        for motion in ("a", "b"):
            obs = simulate(model, urdf, motion)
            hashes[f"train/{case}/{motion}.npz"] = pid_dataset.save_trial(directory, motion, obs)
    return hashes


def train(folder, hashes, case_ids, source, deadline):
    if source not in ("ideal", "central", "forward"):
        raise ValueError("unknown acceleration source")
    with tempfile.TemporaryDirectory(prefix="inertia-fit-") as temp:
        root = Path(temp)
        for name in (*WORKER, *(n for n in loop.COMMON if n.startswith("models/"))):
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(loop.read_regular(loop.ROOT, name))
        for case in case_ids:
            (root / "train" / case).mkdir(parents=True)
            for motion in ("static", "a", "b"):
                name = f"train/{case}/{motion}.npz"
                raw = loop.read_regular(folder, name)
                if sha256(raw).hexdigest() != hashes[name]:
                    raise ValueError("observation hash mismatch")
                if source != "ideal" and motion != "static":
                    raw = strip_acceleration(raw)
                (root / name).write_bytes(raw)
        proc = subprocess.run(
            [sys.executable, "-E", "-s", "-B", "inertia_trial.py", source],
            cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, check=True,
            timeout=loop.remaining(deadline),
            env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
    result = json.loads(proc.stdout, object_pairs_hook=loop.unique_keys)
    loop.fingerprint(result)
    expected = {"ideal"} if source == "ideal" else {source, *(f"noisy_{i}" for i in range(5))}
    if set(result) != set(case_ids):
        raise ValueError("incomplete cases")
    for fits in result.values():
        if set(fits) != expected:
            raise ValueError("incomplete fit conditions")
        for fit in fits.values():
            inertia_score.validate(fit)
    return result


def acceleration_errors(folder, hashes):
    """Scorer only. Use the pre-step accelerations after all candidates are frozen."""
    errors = {"central": [], "forward": [], "central_vs_midpoint": []}
    margin = observation.WINDOW // 2
    for name, expected in hashes.items():
        if not name.startswith("train/") or name.endswith("/static.npz"):
            continue
        raw = loop.read_regular(folder, name)
        if sha256(raw).hexdigest() != expected:
            raise ValueError("observation hash mismatch")
        with np.load(io.BytesIO(raw), allow_pickle=False) as obs:
            v, a = obs["dq"], obs["ddq"]
        i = np.arange(margin, len(v) - margin)
        central = (v[i + 1] - v[i - 1]) / (2 * pid_dataset.DT)
        forward = (v[i + 1] - v[i]) / pid_dataset.DT
        errors["central"].append(central - a[i])
        errors["forward"].append(forward - a[i])
        errors["central_vs_midpoint"].append(central - 0.5 * (a[i] + a[i - 1]))
    metrics = {name: {"max_abs": float(np.max(np.abs(values))),
                      "rms": float(np.sqrt(np.mean(np.square(values))))}
               for name, values in errors.items()}
    if not metrics["central_vs_midpoint"]["max_abs"] <= 1e-8:
        raise ValueError("inconsistent acceleration time grid")
    return metrics


def alignment_summary(rows, acceleration):
    # Apply the unchanged #13 gates independently to the two differentiation methods.
    result = {}
    for method, noisy in (("central", "noisy"), ("forward", "forward_noisy")):
        names = {method: "central", noisy: "noisy", "ideal": "ideal"}
        subset = [{**row, "source": names[row["source"]]} for row in rows if row["source"] in names]
        stats = inertia_score.summarize(subset)
        result[method] = {"clean": stats["central"], "noisy": stats["noisy"],
                          "passes_original_gates": stats["candidate"]}
        result["ideal"] = stats["ideal"]
    result["candidate"] = (result["forward"]["passes_original_gates"]
                           and result["forward"]["clean"]["corrected"] == 0
                           and acceleration["forward"]["max_abs"] <= 1e-8)
    return result


def experiment(folder, report, deadline, *, alignment=False):
    urdf = g1_model.prepare()
    labels = cases()
    hashes = generate(urdf, labels, folder)
    report["observations"] = hashes
    estimates = {}
    sources = ("central", "ideal", "forward") if alignment else ("central", "ideal")
    for source in sources:
        for case, fits in train(folder, hashes, tuple(labels), source, deadline).items():
            if source == "forward":
                fits = {("forward_" + k if k.startswith("noisy_") else k): v for k, v in fits.items()}
            estimates.setdefault(case, {}).update(fits)
    for fits in estimates.values():
        if any(fit["payload"] != fits["central"]["payload"] for fit in fits.values()):
            raise ValueError("inconsistent static parameters")
    path = folder / "estimates.json"
    path.write_text(json.dumps(estimates, indent=2, allow_nan=False) + "\n")
    report["estimates_sha256"] = digest(path)
    frozen = json.loads(path.read_bytes(), object_pairs_hook=loop.unique_keys)
    if frozen != estimates:
        raise ValueError("estimate reload failed")
    if alignment:
        report["acceleration_rad_s2"] = acceleration_errors(folder, hashes)
    motion = "alignment" if alignment else "validation"
    report["validation_hz"] = FREQUENCIES[motion]
    rows = []
    for case, (mass, shape) in labels.items():
        model, actual = plant(urdf, mass, shape)
        obs = simulate(model, urdf, motion)
        hashes[f"validation/{case}.npz"] = pid_dataset.save_trial(folder / "validation", case, obs)
        for key, fit in frozen[case].items():
            loop.remaining(deadline)
            source, seed = key.rsplit("_", 1) if "_" in key else (key, None)
            metrics = inertia_score.evaluate(urdf, fit, actual, obs)
            rows.append({"case": case, "geometry": shape, "mass_kg": mass,
                         "actual_kg_m2": actual.tolist(), "source": source,
                         "seed": int(seed) if seed else None, **metrics})
    report["rows"] = rows
    report["summary"] = (alignment_summary(rows, report["acceleration_rad_s2"])
                         if alignment else inertia_score.summarize(rows))
    report["results_sha256"] = loop.fingerprint([hashes, frozen, rows])
    loop.remaining(deadline)


def run(*, alignment=False):
    start = time.monotonic()
    folder = loop.ROOT / "scoring" / ("inertia-" + uuid4().hex[:12])
    if folder.parent.is_symlink():
        raise loop.Stop("forbidden_input")
    folder.mkdir(mode=0o700, parents=True)
    report = {"issue": 14 if alignment else 13, "started_utc": datetime.now(UTC).isoformat(),
              "completed": False, **lab.provenance()}
    for name in (*WORKER, "inertia_study.py", "inertia_score.py", "pid_trial.py", "pid_dataset.py",
                 "com_study.py", "com_score.py", "score.py", "experiment_loop.py",
                 "observation_study.py", "excitation.py"):
        report["sha256"][name] = digest(loop.ROOT / name)
    report["packages"].update({key: version(key) for key in ("pin", "scipy")})

    def timeout(*_):
        raise TimeoutError("inertia study timed out")

    previous = signal.signal(signal.SIGALRM, timeout)
    try:
        signal.alarm(SECONDS)
        experiment(folder, report, start + SECONDS, alignment=alignment)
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", action="store_true", help="compare central and forward differences (#14)")
    path, result = run(alignment=parser.parse_args().alignment)
    print(path)
    if not result["completed"]:
        sys.exit(result["error"])
