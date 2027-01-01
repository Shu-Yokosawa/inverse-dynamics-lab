"""Fit one acceleration condition from anonymous static and dynamic records."""

import json
import sys
from pathlib import Path

import numpy as np

import com_fit
import g1_model
import inertia_fit
import observation


ESTIMATED = ("central", "forward")


def load(path, source):
    with np.load(path, allow_pickle=False) as archive:
        if source in ESTIMATED and "ddq" in archive.files:
            raise ValueError("estimated acceleration must not receive ddq")
        obs = dict(archive)
    margin = observation.WINDOW // 2
    if source in ESTIMATED:
        # Retain exactly the clean #7 centers for both estimates, even at the edges.
        result = observation.reconstruct(obs, "clean", "central", np.random.default_rng(0))
        if source == "forward":
            i = margin + np.arange(len(result["time"]))
            result["ddq"] = (obs["dq"][i + 1] - obs["dq"][i]) / observation.DT
            if not np.isfinite(result["ddq"]).all():
                raise ValueError("nonfinite forward acceleration")
        return result
    if source != "ideal" or set(obs) != {"time", "q", "dq", "ddq", "tau"}:
        raise ValueError("unexpected acceleration input")
    return {key: values[margin:-margin] for key, values in obs.items()}


def fit_all(source):
    urdf = g1_model.prepare()
    results = {}
    for i, folder in enumerate(sorted(Path("train").iterdir())):
        with np.load(folder / "static.npz", allow_pickle=False) as data:
            if set(data.files) != {"q", "tau"}:
                raise ValueError("unexpected static inputs")
            payload = com_fit.fit(urdf, data["q"], data["tau"])["free"]
        inputs = [load(folder / name, source) for name in ("a.npz", "b.npz")]
        fits = {source: inertia_fit.fit(urdf, payload, inputs)}
        if source in ESTIMATED:
            for seed in range(5):
                trials = []
                for j, obs in enumerate(inputs):
                    rng = np.random.default_rng([seed, i, j])
                    noise = rng.normal(0, 0.002, obs["tau"].shape)
                    trials.append({**obs, "tau": obs["tau"] + noise})
                fits[f"noisy_{seed}"] = inertia_fit.fit(urdf, payload, trials)
        results[folder.name] = {key: {**value, "payload": payload} for key, value in fits.items()}
    return results


if __name__ == "__main__":
    json.dump(fit_all(sys.argv[1]), sys.stdout, allow_nan=False)
