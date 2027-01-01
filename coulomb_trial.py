"""Train on one acceleration source in a fresh directory without validation data."""

import json
import sys
from pathlib import Path

import numpy as np

import coulomb_fit
import g1_model
import observation


def load(path, source):
    with np.load(path, allow_pickle=False) as archive:
        obs = dict(archive)
    if source == "central":
        return observation.reconstruct(obs, "clean", "central", np.random.default_rng(0))
    if source != "ideal" or set(obs) != {"time", "q", "dq", "ddq", "tau"}:
        raise ValueError("unexpected observation fields or acceleration source")
    margin = observation.WINDOW // 2
    return {key: values[margin:-margin] for key, values in obs.items()}


def fit(source):
    urdf = g1_model.prepare()
    result = {}
    for case in sorted(Path("train").iterdir()):
        trials = [load(case / f"{name}.npz", source) for name in ("slow", "fast")]
        result[case.name] = coulomb_fit.fit_case(urdf, trials)
    return result


if __name__ == "__main__":
    json.dump(fit(sys.argv[1]), sys.stdout, allow_nan=False)
