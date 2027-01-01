"""Trusted generation of split PID observations and separate scoring material."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np

import excitation
import g1_model
import pid_trial
from trial_record import UNITS, digest


DT = 0.002
SPLITS = {"train": ("slow", "fast"), "validation": ("medium",), "final": ("smooth",)}


def reference(name: str, dt: float = DT):
    """Half a second of holding followed by two seconds of motion."""
    t = np.arange(round(2.5 / dt)) * dt
    u = np.maximum(t - 0.5, 0.0)
    center = np.array([0.05, -0.22, 0.1, 0.65, 0.03, 0.05, 0.02])
    amplitude = np.array([0.10, 0.06, -0.07, 0.28, -0.08, 0.09, 0.08])
    if name == "static":
        return np.tile(center, (len(t), 1)), np.zeros((len(t), 7))
    if name == "smooth":
        # Out and back with zero endpoint velocity and acceleration.
        x = np.minimum(u, 2 - u)
        position = 2 * x**3 * (10 - 15 * x + 6 * x**2) - 1
        speed = 60 * x**2 * (1 - x)**2 * np.sign(1 - u)
    else:
        frequency, scale, direction = {
            "slow": (0.5, 1.0, 1), "fast": (1.0, 0.75, -1), "medium": (0.75, 0.85, 1),
        }[name]
        if name == "fast":
            center += np.array([-0.18, 0.1, 0, 0.1, 0, 0, 0])
        omega = 2 * np.pi * frequency
        position = direction * scale * np.cos(omega * u)
        speed = -direction * scale * omega * np.sin(omega * u)
    return center + np.outer(position, amplitude), np.outer(speed, amplitude)


def cases(seed):
    rng = np.random.default_rng(seed)
    # Shuffle before assigning identifiers. The seed and case labels stay with the scorer.
    labels = rng.permutation(["baseline", "mass", "viscosity", "both"])
    return {
        f"case_{i}": {
            "label": str(label),
            "mass_kg": float(rng.uniform(0.08, 0.18)) if label in ("mass", "both") else 0.0,
            "viscosity_Nms": float(rng.uniform(0.04, 0.12)) if label in ("viscosity", "both") else 0.0,
        } for i, label in enumerate(labels)
    }


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def save_trial(dest, name, obs):
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{name}.npz"
    np.savez(path, **{key: obs[key] for key in UNITS})
    return digest(path)


def generate(urdf: bytes, seed: int, public: Path, private: Path, *, small=False):
    """Only train/ and validation/ are exported. No final scores are computed."""
    truth = cases(seed)
    if small:
        for params in truth.values():
            params["mass_kg"] *= 0.01
            params["viscosity_Nms"] *= 0.01
    write_json(private / "truth.json", {"seed": seed, "cases": truth})
    schema = {
        "dt_s": DT, "steps": round(2.5 / DT), "units": UNITS,
        "joint_names": json.loads((g1_model.MODEL / "model.json").read_bytes())["active"],
        "nominal_sha256": sha256(urdf).hexdigest(),
    }
    report = {"training": {}}
    matrices = {}
    coarse = None
    floor = 0.0
    for split, trajectories in SPLITS.items():
        folder = (private if split == "final" else public) / split
        files = {}
        for trajectory in trajectories:
            q_ref, dq_ref = reference(trajectory)
            for case, params in truth.items():
                mass, drag = params["mass_kg"], params["viscosity_Nms"]
                obs = pid_trial.simulate(excitation.with_payload(urdf, mass), urdf, drag,
                                         q_ref, dq_ref, DT)
                key = f"{case}/{trajectory}"
                files[key] = save_trial(folder / case, trajectory, obs)
                # Keep requested torque and targets outside estimator inputs.
                controls = private / "controls" / case
                controls.mkdir(parents=True, exist_ok=True)
                np.savez(controls / f"{trajectory}.npz", q_ref=q_ref, dq_ref=dq_ref,
                         tau_requested=obs["tau_requested"])
                if split != "train":
                    continue
                X, y = excitation.regression(urdf, obs)
                residual = float(np.max(np.abs(y - X @ [mass, drag])))
                if not np.isfinite(residual) or residual > 1e-6:
                    raise ValueError(f"excessive inverse dynamics residual in {key}")
                if params["label"] == "baseline":
                    floor = max(floor, residual)
                    if trajectory == "slow":
                        coarse = obs
                velocity = obs["dq"][:, excitation.ELBOW]
                if not (velocity.min() < -0.1 and velocity.max() > 0.1):
                    raise ValueError(f"missing elbow reversal in {key}")
                matrices[key] = X
                report["training"][key] = {
                    "max_residual_Nm": residual,
                    "saturated_steps": int(np.any(obs["tau_requested"] != obs["tau"], axis=1).sum()),
                }
        write_json(folder / "index.json", {**schema, "files_sha256": files})

    if coarse is None:
        raise ValueError("missing nominal trajectory for timestep check")
    fine = pid_trial.simulate(urdf, urdf, 0, *reference("slow", DT / 2), DT / 2)
    if not np.allclose(coarse["time"], fine["time"][::2], atol=1e-12, rtol=0):
        raise ValueError("misaligned timestep check")
    report["half_step_max_difference"] = {
        field: float(np.max(np.abs(coarse[field] - fine[field][::2]))) for field in ("q", "dq")
    }
    _, y = excitation.regression(urdf, fine)
    fine_error = float(np.max(np.abs(y)))
    if not np.isfinite(fine_error) or fine_error > 1e-6:
        raise ValueError("excessive half-step residual")
    report.update(nominal_max_Nm=floor, half_step_max_Nm=fine_error)
    floor = max(floor, fine_error)
    for key, matrix in matrices.items():
        result = excitation.sensitivity(matrix, floor)
        report["training"][key].update(result)
        if not result["identifiable"]:
            raise ValueError(f"insufficient excitation in {key}")

    static = pid_trial.simulate(urdf, urdf, 0, *reference("static"), DT)
    save_trial(private / "checks", "static", static)
    X, _ = excitation.regression(urdf, static)
    report["static"] = excitation.sensitivity(X, floor)
    if report["static"]["weak"] != ["viscosity"]:
        raise ValueError("expected only viscosity to be unobservable at rest")
    write_json(private / "diagnostics.json", report)
