import json
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import com_study
import g1_model
import inertia_fit
import inertia_score as scoring
import inertia_study as study
import inertia_trial
import pid_dataset


def test_com_to_tensor_to_reloaded_model(tmp_path):
    urdf = g1_model.prepare()
    labels = {"case_0": (0.12, "rotated")}
    hashes = study.generate(urdf, labels, tmp_path)
    fit = study.train(tmp_path, hashes, tuple(labels), "ideal", time.monotonic() + 30)["case_0"]["ideal"]
    model, actual = study.plant(urdf, *labels["case_0"])
    assert np.all(np.abs(actual[np.triu_indices(3, 1)]) > 1e-6)
    np.testing.assert_allclose(fit["tensor"], actual, atol=1e-12, rtol=0)
    root = ET.fromstring(scoring.rebuild(urdf, fit["payload"], fit["tensor"]))
    joint = root.find("joint[@name='payload_mount']")
    assert joint.find("parent").get("link") == "right_rubber_hand"
    np.testing.assert_allclose(np.fromstring(joint.find("origin").get("xyz"), sep=" "),
                               [0.08, 0.012, -0.008], atol=1e-12, rtol=0)
    assert joint.find("origin").get("rpy") == "0 0 0"
    body = root.find("link[@name='payload']/inertial")
    assert body.find("origin").get("rpy") == body.find("origin").get("xyz") == "0 0 0"
    for i, a in enumerate("xyz"):
        for j, b in enumerate("xyz"):
            if i <= j:
                assert float(body.find("inertia").get(f"i{a}{b}")) == fit["tensor"][i][j]
    obs = study.simulate(model, urdf, "validation")
    result = scoring.evaluate(urdf, fit, actual, obs)
    assert result["fitted"]["torque_Nm"] < 1e-10
    assert result["fitted"]["angle_rad"] < 1e-10
    assert result["fitted"]["reload_error_Nm"] < 1e-10
    assert result["sphere"]["torque_Nm"] > 1e-4
    assert result["sphere"]["angle_rad"] is None and result["sphere"]["invalid_windows"]


@pytest.mark.parametrize("method", ["central", "forward"])
def test_worker_does_not_see_validation_or_acceleration(tmp_path, monkeypatch, method):
    folder = tmp_path / "train/case_0"
    folder.mkdir(parents=True)
    np.savez(folder / "static.npz", q=com_study.POSES, tau=com_study.POSES)
    hashes = {"train/case_0/static.npz": study.digest(folder / "static.npz")}
    time_s = np.arange(50) * 0.002
    v = np.tile(time_s[:, None], (1, 7))
    obs = dict(time=time_s, q=v, dq=v, ddq=2 * np.ones_like(v), tau=v)
    for name in ("a", "b"):
        hashes[f"train/case_0/{name}.npz"] = pid_dataset.save_trial(folder, name, obs)
    (tmp_path / "validation").mkdir()
    (tmp_path / "truth.json").write_text("{}")

    def inspect(command, *, cwd, **kwargs):
        root = Path(cwd)
        assert command[-1] == method
        for name in ("inertia_study.py", "inertia_score.py", "truth.json", "validation"):
            assert not (root / name).exists()
        for name in ("a", "b"):
            path = root / "train/case_0" / f"{name}.npz"
            with np.load(path) as inputs:
                assert set(inputs.files) == {"q", "dq", "time", "tau"}
            central = inertia_trial.load(path, method)
            ideal = inertia_trial.load(folder / path.name, "ideal")
            np.testing.assert_array_equal(central["time"], ideal["time"])
            np.testing.assert_allclose(central["ddq"], 1)
            np.testing.assert_allclose(ideal["ddq"], 2)
        return subprocess.CompletedProcess(command, 0, stdout=b"{}")

    monkeypatch.setattr(subprocess, "run", inspect)
    with pytest.raises(ValueError, match="incomplete cases"):
        study.train(tmp_path, hashes, ("case_0",), method, time.monotonic() + 10)
    (folder / "a.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        study.train(tmp_path, hashes, ("case_0",), method, time.monotonic() + 10)


def test_alignment_scores_same_centers_and_new_motion(tmp_path):
    n = 70
    dt = pid_dataset.DT
    a = np.tile(np.arange(n, dtype=float)[:, None], (1, 7))
    v = np.vstack([np.zeros((1, 7)), np.cumsum(dt * a[:-1], axis=0)])
    obs = dict(time=np.arange(n) * dt, q=np.zeros_like(a), dq=v, ddq=a, tau=np.zeros_like(a))
    value = pid_dataset.save_trial(tmp_path / "train/test", "a", obs)
    errors = study.acceleration_errors(tmp_path, {"train/test/a.npz": value})
    assert errors["central"]["rms"] == pytest.approx(0.5)
    assert errors["central_vs_midpoint"]["max_abs"] < 1e-10
    assert errors["forward"]["max_abs"] < 1e-10
    obs["ddq"][30, 0] += 1.
    value = pid_dataset.save_trial(tmp_path / "train/test", "a", obs)
    with pytest.raises(ValueError, match="inconsistent acceleration time grid"):
        study.acceleration_errors(tmp_path, {"train/test/a.npz": value})
    q, _ = study.reference("alignment")
    for key in ("a", "b", "validation"):
        assert not np.array_equal(q, study.reference(key)[0])


@pytest.mark.parametrize("bad", [
    np.eye(2), np.diag([1., 1., -0.1]), np.diag([1., 1., 2.1]), np.full((3, 3), np.nan),
    [[1, 0.1, 0], [0, 1, 0], [0, 0, 1]],
])
def test_reject_invalid_reloaded_tensor(bad):
    with pytest.raises(ValueError):
        scoring.physical(bad)


def test_correction_survives_serialization_and_is_checked():
    raw = np.diag([1., 1., 2.6]) * 1e-4
    tensor, corrected = inertia_fit._correct(raw)
    fit = {"payload": {"mass_kg": 0.12, "com_m": [0.08, 0., 0.]},
           "diagnostics": {"rank": 6, "condition": 1.2},
           "raw": raw.tolist(), "tensor": tensor.tolist(), "corrected": corrected,
           "correction_norm": float(np.linalg.norm(tensor - raw))}
    scoring.validate(json.loads(json.dumps(fit)))
    with pytest.raises(ValueError, match="inconsistent"):
        scoring.validate({**fit, "corrected": False})
    with pytest.raises(ValueError, match="inconsistent"):
        scoring.validate({**fit, "tensor": (np.eye(3) * 1e-4).tolist()})


def test_primary_gate_requires_inertia_accuracy_even_if_torque_improves():
    row = {"geometry": "box", "source": "central", "corrected": False,
           "errors": {"tensor": {"relative": 0.11, "signed_kg_m2": [0.] * 6}},
           "sphere": {"torque_Nm": 1.0}, "fitted": {"torque_Nm": 0.2}}
    assert not scoring.passes(row)
    row["errors"]["tensor"]["relative"] = 0.1
    assert scoring.passes(row)
    row["geometry"] = "sphere"
    row["sphere"]["torque_Nm"] = 0
    assert not scoring.passes(row)
    row["source"] = "ideal"
    row["errors"]["tensor"]["relative"] = 0.001
    assert scoring.passes(row)
    assert not scoring.passes({**row, "corrected": True})
