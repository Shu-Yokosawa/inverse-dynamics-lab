import json
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import com_fit
import com_score
import com_study as study
import g1_model
import pid_dataset
import pid_trial


def test_hand_frame_translation_and_independent_dynamic_replay():
    urdf = g1_model.prepare()
    payload = {"mass_kg": 0.13, "com_m": [0.06, 0.025, -0.02]}
    plant = com_score.payload(urdf, payload)
    root = ET.fromstring(plant)
    mount = root.find("joint[@name='payload_mount']")
    assert mount.find("parent").get("link") == "right_rubber_hand"
    assert list(map(float, mount.find("origin").get("xyz").split())) == payload["com_m"]
    q = study.POSES
    fit = com_fit.fit(urdf, q, study.holding_torque(plant, q))
    obs = pid_trial.simulate(plant, urdf, 0, *pid_dataset.reference("medium"), pid_dataset.DT)
    free = com_score.evaluate(urdf, fit["free"], payload, obs)
    fixed = com_score.evaluate(urdf, fit["fixed"], payload, obs)
    assert free["distance_mm"] < 1e-8 and free["torque_Nm"] < 1e-10
    assert free["angle_rad"] < 1e-10
    assert fixed["distance_mm"] > 30 and fixed["torque_Nm"] > 1e-3
    assert fixed["invalid_windows"] and fixed["angle_rad"] is None


def test_only_static_observations_reach_worker(tmp_path, monkeypatch):
    urdf = g1_model.prepare()
    order, expected = study.generate(urdf, study.cases(), tmp_path)
    assert len(set(order)) == len(order) == 176
    (tmp_path / "truth.json").write_text("{}")
    (tmp_path / "validation").mkdir()

    def inspect(command, *, cwd, **kwargs):
        root = Path(cwd)
        assert not (root / "validation").exists() and not (root / "truth.json").exists()
        assert not (root / "com_score.py").exists() and not (root / "com_study.py").exists()
        with np.load(root / "static.npz") as obs:
            assert set(obs.files) == {"q", "tau"}
            assert obs["q"].shape == (8, 7) and obs["tau"].shape == (176, 8, 7)
            row = com_fit.fit(urdf, obs["q"], obs["tau"][order.index(("empty", None))])
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps([row] * len(order)).encode())

    monkeypatch.setattr(subprocess, "run", inspect)
    study.train(tmp_path, expected, len(order), time.monotonic() + 10)
    (tmp_path / "static.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        study.train(tmp_path, expected, len(order), time.monotonic() + 10)


@pytest.mark.parametrize("mass,xyz", [
    (0., [0., 0., 0.]), (0.005, [0.1, 0., 0.]), (-1., None), (True, None),
    (0.1, None), (0.1, [0., 0.]), (0.1, [0., np.inf, 0.]), (0.1, [0., 0., 0.31]),
])
def test_reject_invalid_reload(mass, xyz):
    with pytest.raises(ValueError):
        com_score.validate({"mass_kg": mass, "com_m": xyz})


def test_boundary_roundoff_matches_estimator():
    for distance in (0.3, 0.3 + 5e-13):
        com_score.validate(com_fit._payload(0.08, np.array([distance, 0., 0.])))
    with pytest.raises(ValueError):
        com_score.validate({"mass_kg": 0.08, "com_m": [0.3 + 2e-12, 0., 0.]})


def test_summary_does_not_hide_control_failures():
    perfect = {"mass_error_kg": 0., "xyz_error_mm": [0., 0., 0.], "distance_mm": 0.,
               "torque_Nm": 0., "angle_rad": 0., "invalid_windows": []}
    rows = []
    for condition, count in (("clean", 1), ("noisy", 10)):
        for seed in range(count):
            for case, truth in study.cases().items():
                fixed = {**perfect, "torque_Nm": 0.01}
                rows.append({"condition": condition, "case": case, "truth": truth, "fixed": fixed,
                             "free": perfect.copy(), "seed": None if condition == "clean" else seed})
    assert com_score.summarize(rows)["candidate"]
    shifted = next(r for r in rows if r["case"] == "x_80")
    shifted["free"].update(torque_Nm=0.009, invalid_windows=[{"step": 12}], angle_rad=None)
    result = com_score.summarize(rows)
    assert not result["candidate"]
    assert result["clean"]["shifted"]["free"]["angle_rad"] is None
    assert result["clean"]["shifted"]["free"]["invalid_windows"] == 1
    with pytest.raises(ValueError, match="incomplete"):
        com_score.summarize(rows[1:])
