"""Fit payloads from the anonymous static joint angles and holding torques only."""

import json
import sys

import numpy as np

import com_fit
import g1_model


def fit_all():
    urdf = g1_model.prepare()
    with np.load("static.npz", allow_pickle=False) as data:
        if set(data.files) != {"q", "tau"}:
            raise ValueError("unexpected static observation fields")
        q, torques = data["q"], data["tau"]
    return [com_fit.fit(urdf, q, tau) for tau in torques]


if __name__ == "__main__":
    json.dump(fit_all(), sys.stdout, allow_nan=False)
