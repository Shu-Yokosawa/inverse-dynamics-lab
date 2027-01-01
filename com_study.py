"""Study hand-frame center of mass recovery from multiple static poses (#12)."""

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

import mujoco as mj
import numpy as np

import com_score
import experiment_loop as loop
import g1_model
import lab
import pid_dataset
import pid_trial
import score
from trial_record import digest


SECONDS = 120
SIGMA_NM = 0.002
POSES = np.array([
    [0.05, -0.22, 0.10, 0.65, 0.03, 0.05, 0.02],
    [-0.6, -0.6, 0.4, 1.0, 0.7, -0.45, 0.3],
    [0.4, -0.15, -0.6, 0.4, -0.9, 0.65, -0.4],
    [-0.9, -0.45, 0.8, 1.25, -0.6, -0.3, 0.75],
    [0.25, -0.85, -0.25, 1.1, 1.1, 0.35, -0.65],
    [-0.25, -0.3, -0.8, 0.3, 0.55, 0.8, 0.55],
    [0.65, -0.5, 0.3, 0.55, -1.25, -0.7, 0.4],
    [-0.7, -0.2, 0.5, 0.75, 1.4, 0.55, -0.8],
])
CENTERS = {
    "centered": com_score.FIXED, "x": [0.11, 0., 0.], "y": [0.08, -0.025, 0.],
    "z": [0.08, 0., 0.02], "xyz": [0.06, 0.025, -0.02],
}
WORKER = ("com_trial.py", "com_fit.py", "g1_model.py")


def cases():
    result = {"empty": {"mass_kg": 0., "com_m": None}}
    for grams in (80, 130, 180):
        for label, center in CENTERS.items():
            result[f"{label}_{grams}"] = {"mass_kg": grams / 1000, "com_m": center}
    return result


def holding_torque(urdf, poses):
    """Synthesize static measurements in MuJoCo and independently check equilibrium."""
    model = mj.MjModel.from_xml_string(urdf.decode())
    data = mj.MjData(model)
    torques = []
    for q in poses:
        mj.mj_resetData(model, data)
        data.qpos[:] = q
        mj.mj_inverse(model, data)
        tau = data.qfrc_inverse.copy()
        data.qfrc_applied[:] = tau
        mj.mj_forward(model, data)
        if score.check_state(model, data) or np.max(np.abs(data.qacc)) > 1e-8:
            raise ValueError("invalid static equilibrium")
        torques.append(tau)
    return np.array(torques)


def generate(urdf, truth, folder):
    clean = np.stack([holding_torque(com_score.payload(urdf, item), POSES) for item in truth.values()])
    samples = []
    for seed in (None, *range(10)):
        data = clean if seed is None else clean + np.random.default_rng(seed).normal(0, SIGMA_NM, clean.shape)
        samples.extend((case, seed, tau) for case, tau in zip(truth, data, strict=True))
    np.random.default_rng(12001).shuffle(samples)
    path = folder / "static.npz"
    np.savez(path, q=POSES, tau=np.stack([sample[2] for sample in samples]))
    return [(case, seed) for case, seed, _ in samples], digest(path)


def validate_estimates(fits, count):
    if not isinstance(fits, list) or len(fits) != count:
        raise ValueError("incomplete estimates")
    for fit in fits:
        if set(fit) != {"free", "fixed", "diagnostics"}:
            raise ValueError("invalid estimate fields")
        for mode in ("fixed", "free"):
            com_score.validate(fit[mode])
        if fit["fixed"]["com_m"] not in (None, com_score.FIXED):
            raise ValueError("baseline center changed")
        info = fit["diagnostics"]
        if info["rank"] != 4 or not 1 <= info["condition"] <= 100:
            raise ValueError("insufficient static poses")


def train(folder, expected, count, deadline):
    raw = loop.read_regular(folder, "static.npz")
    if sha256(raw).hexdigest() != expected:
        raise ValueError("observation hash mismatch")
    with tempfile.TemporaryDirectory(prefix="com-fit-") as temp:
        root = Path(temp)
        for name in (*WORKER, *(n for n in loop.COMMON if n.startswith("models/"))):
            target = root / name
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(loop.read_regular(loop.ROOT, name))
        (root / "static.npz").write_bytes(raw)
        result = subprocess.run(
            [sys.executable, "-E", "-s", "-B", "com_trial.py"], cwd=root, check=True,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, timeout=loop.remaining(deadline),
            env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
    fits = json.loads(result.stdout, object_pairs_hook=loop.unique_keys)
    loop.fingerprint(fits)
    validate_estimates(fits, count)
    path = folder / "estimates.json"
    path.write_bytes(result.stdout)
    return digest(path)


def experiment(folder, report, deadline):
    urdf = g1_model.prepare()
    truth = cases()
    order, static_hash = generate(urdf, truth, folder)
    report["static_sha256"] = static_hash
    report["estimates_sha256"] = train(folder, static_hash, len(order), deadline)
    raw = loop.read_regular(folder, "estimates.json")
    if sha256(raw).hexdigest() != report["estimates_sha256"]:
        raise ValueError("estimate hash mismatch")
    fits = json.loads(raw)
    validate_estimates(fits, len(order))
    # Only now generate one common held-out motion for each physical case.
    validation = {}
    hashes = {}
    for case, item in truth.items():
        plant = com_score.payload(urdf, item)
        obs = pid_trial.simulate(plant, urdf, 0., *pid_dataset.reference("medium"), pid_dataset.DT)
        hashes[case] = pid_dataset.save_trial(folder / "validation", case, obs)
        validation[case] = obs
    report["validation_sha256"] = hashes
    rows = []
    for (case, seed), fit in zip(order, fits, strict=True):
        loop.remaining(deadline)
        row = {"case": case, "seed": seed, "condition": "clean" if seed is None else "noisy",
               "truth": truth[case]}
        for mode in ("fixed", "free"):
            row[mode] = com_score.evaluate(urdf, fit[mode], truth[case], validation[case])
        rows.append(row)
    report["rows"] = rows
    report["summary"] = com_score.summarize(rows)
    report["results_sha256"] = loop.fingerprint([static_hash, fits, hashes, rows])
    loop.remaining(deadline)


def run():
    start = time.monotonic()
    folder = loop.ROOT / "scoring" / ("com-" + uuid4().hex[:12])
    if folder.parent.is_symlink():
        raise loop.Stop("forbidden_input")
    folder.mkdir(mode=0o700, parents=True)
    report = {"issue": 12, "sigma_Nm": SIGMA_NM, "started_utc": datetime.now(UTC).isoformat(),
              "completed": False, **lab.provenance()}
    for name in (*WORKER, "com_study.py", "com_score.py", "pid_trial.py", "pid_dataset.py",
                 "experiment_loop.py", "score.py", "excitation.py"):
        report["sha256"][name] = digest(loop.ROOT / name)
    report["packages"]["pin"] = version("pin")

    def timeout(*_):
        raise TimeoutError("center of mass study timed out")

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
