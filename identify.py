"""Fit G1 payload mass and elbow viscosity from training observations only."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

import excitation
import g1_model
import m1_data


def fit_case(urdf: bytes, trials: list[dict]) -> dict:
    if not trials:
        raise ValueError("no training observations")
    matrices, residuals = zip(*(excitation.regression(urdf, obs) for obs in trials))
    matrix = np.vstack(matrices)
    sensitivity = excitation.sensitivity(matrix, floor_nm=1e-12)
    if not sensitivity["identifiable"]:
        if sensitivity["weak"]:
            reason = "weak signal for " + ", ".join(sensitivity["weak"])
        else:
            reason = f"rank={sensitivity['rank']}, condition={sensitivity['condition']}"
        raise ValueError(f"insufficient excitation: {reason}")

    parameters, _ = nnls(matrix, np.concatenate(residuals))
    parameters[parameters <= 1e-12] = 0.0
    return {"mass_kg": float(parameters[0]), "viscosity_Nms": float(parameters[1]),
            "sensitivity": sensitivity}


def fit(train: Path, output: Path) -> dict:
    urdf = g1_model.prepare()
    observations = m1_data.load_split(train, urdf, "train")
    cases = {}
    for name in m1_data.CASES:
        try:
            cases[name] = fit_case(urdf, observations[name])
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from error

    result = {"nominal_sha256": sha256(urdf).hexdigest(),
              "train_sha256": sha256((train / "index.json").read_bytes()).hexdigest(),
              "cases": cases}
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        fit(args.train, args.output)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
