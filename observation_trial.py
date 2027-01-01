"""Run one side of the M2 observation study in an isolated working directory."""

import json
import sys
from pathlib import Path

import numpy as np

import g1_model
import m1_data


METHODS = ("central", "savgol")
CONDITIONS = ("clean", "noise_001", "noise_005", "delay_1", "delay_3", "drop_01", "drop_05")
FIELDS = ("mass_kg", "viscosity_Nms")


def plan():
    for condition in CONDITIONS:
        random = condition.startswith(("noise_", "drop_"))
        for seed in range(10 if random else 1):
            for method in METHODS:
                yield {"condition": condition, "seed": seed if random else None, "method": method}


def fit():
    import identify
    from observation import reconstruct

    urdf = g1_model.prepare()
    training = {}
    for case in m1_data.CASES:
        training[case] = []
        for name in m1_data.TRAJECTORIES["train"]:
            with np.load(Path("train") / case / f"{name}.npz", allow_pickle=False) as obs:
                training[case].append(dict(obs))

    rows = []
    for spec in plan():
        estimates = {}
        for i, (case, trials) in enumerate(training.items()):
            samples = [
                reconstruct(obs, spec["condition"], spec["method"],
                            np.random.default_rng([spec["seed"] or 0, i, j]))
                for j, obs in enumerate(trials)
            ]
            result = identify.fit_case(urdf, samples)
            estimates[case] = {key: result[key] for key in FIELDS}
            estimates[case]["samples"] = [len(sample["time"]) for sample in samples]
        rows.append({**spec, "estimates": estimates})
    return rows


def validate(rows):
    import score

    for spec, row in zip(plan(), rows, strict=True):
        if row != {**spec, "estimates": row["estimates"]} or set(row["estimates"]) != set(m1_data.CASES):
            raise ValueError("unexpected study plan or cases")
        for entry in row["estimates"].values():
            if set(entry) != {*FIELDS, "samples"}:
                raise ValueError("unexpected estimate")
            score.parameters(entry)
            if len(entry["samples"]) != 2 or not all(
                    type(n) is int and 0 < n <= m1_data.STEPS for n in entry["samples"]):
                raise ValueError("invalid training sample counts")


def evaluate(rows):
    import score

    validate(rows)
    urdf = g1_model.prepare()
    validation = m1_data.load_split(Path("validation"), urdf, "validation")
    for row in rows:
        row["scores"] = {}
        for case, (obs,) in validation.items():
            result = score.evaluate(urdf, obs, score.parameters(row["estimates"][case]))
            failures = result["angle_rad"].get("invalid_windows", {})
            if any(f["reason"] == "divergence" for group in failures.values() for f in group):
                raise ValueError(f"replay diverged: {case}, {row['condition']}, {row['method']}")
            row["scores"][case] = result
    return rows


if __name__ == "__main__":
    if sys.argv[1:] == ["fit"]:
        results = fit()
    elif sys.argv[1:] == ["evaluate"]:
        results = evaluate(json.load(sys.stdin))
    else:
        sys.exit("expected fit or evaluate")
    json.dump(results, sys.stdout, allow_nan=False)
