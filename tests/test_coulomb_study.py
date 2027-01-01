import itertools
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

import coulomb_fit
import coulomb_score as scoring
import coulomb_study as study
import coulomb_trial
import excitation
import g1_model
import pid_dataset
import pid_trial
import score


def test_matched_factorial_design():
    cases = study.cases()
    assert len(cases) == 24 and cases == study.cases()
    for repeat in range(3):
        group = [params for i, params in cases.values() if i == repeat]
        assert {tuple(x > 0 for x in scoring.parameters(p)) for p in group} == set(
            itertools.product((False, True), repeat=3))
        for key in scoring.FIELDS:
            assert len({p[key] for p in group}) == 2


@pytest.mark.parametrize("source", ["central", "ideal"])
def test_worker_only_gets_required_train_columns(tmp_path, monkeypatch, source):
    n = 80
    obs = dict.fromkeys(("q", "dq", "tau"), np.zeros((n, 7)))
    obs.update(time=np.arange(n) * 0.002, ddq=np.ones((n, 7)))
    hashes = {f"train/test/{name}.npz": pid_dataset.save_trial(tmp_path / "train/test", name, obs)
              for name in ("slow", "fast")}
    (tmp_path / "validation").mkdir()
    (tmp_path / "truth.json").write_text("{}")

    def inspect(command, *, cwd, **kwargs):
        root = Path(cwd)
        assert not (root / "validation").exists() and not (root / "truth.json").exists()
        assert not (root / "coulomb_study.py").exists()
        assert not (root / "coulomb_score.py").exists()
        assert command[-1] == source
        for name in hashes:
            with np.load(root / name) as data:
                assert ("ddq" in data) == (source == "ideal")
            result = coulomb_trial.load(root / name, source)
            np.testing.assert_array_equal(result["time"], obs["time"][12:-12])
            assert np.all(result["ddq"] == (1 if source == "ideal" else 0))
        params = dict.fromkeys(scoring.FIELDS, 0)
        out = {"test": {"two": params, "three": params, "diagnostics": {"rank": 3, "condition": 5}}}
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(out).encode())

    monkeypatch.setattr(subprocess, "run", inspect)
    study.train(tmp_path, ["test"], hashes, source, time.monotonic() + 10)
    (tmp_path / "train/test/slow.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        study.train(tmp_path, ["test"], hashes, source, time.monotonic() + 10)


@pytest.mark.parametrize("fc", [0.0, 0.06])
def test_joint_balance_and_independent_prediction(fc):
    urdf = g1_model.prepare()
    mass, drag = 0.11, 0.08
    plant = excitation.with_payload(urdf, mass)

    def trial(name):
        args = plant, urdf, drag, *pid_dataset.reference(name), pid_dataset.DT
        data = pid_trial.simulate(*args, coulomb_Nm=fc)
        if not fc:
            for key, expected in pid_trial.simulate(*args).items():
                np.testing.assert_array_equal(data[key], expected)
        return {key: data[key] for key in study.UNITS}

    train = [trial(name) for name in ("slow", "fast")]
    result = coulomb_fit.fit_case(urdf, train)
    held_out = trial("medium")
    speed = held_out["dq"][:, 3]
    resist = -score.torque_error(plant, drag, held_out)[:, 3]
    assert speed.min() < -0.1 and speed.max() > 0.1
    assert np.max(np.abs(resist - fc * np.tanh(speed / 0.05))) < 1e-10
    assert np.min(resist * speed) >= -1e-10
    truth = dict(zip(scoring.FIELDS, (mass, drag, fc)))
    assert result["three"] == pytest.approx(truth, abs=1e-10)
    metrics = scoring.evaluate(urdf, result["three"], truth, held_out)
    assert metrics["torque_Nm"] < 1e-10
    assert metrics["angle_rad"] < 1e-10
    assert metrics["invalid_windows"] == []
    if fc:
        baseline = scoring.evaluate(urdf, result["two"], truth, held_out)
        assert baseline["torque_Nm"] > 1e-4
        assert scoring.decision(baseline, metrics, True)
    else:
        assert result["three"]["coulomb_Nm"] == 0


@pytest.mark.parametrize("value", [-0.1, np.nan, np.inf, True])
def test_invalid_coulomb_rejected(value):
    with pytest.raises(ValueError, match="Coulomb"):
        scoring.parameters(dict(mass_kg=0, viscosity_Nms=0, coulomb_Nm=value))
    with pytest.raises(ValueError, match="Coulomb"):
        pid_trial.simulate(b"", b"", 0, None, None, 0.002, coulomb_Nm=value)


def test_decision_requires_each_case_and_keeps_invalid_angles():
    assert scoring.decision({"torque_Nm": 1.0}, {"torque_Nm": 0.8}, True)
    assert not scoring.decision({"torque_Nm": 1.0}, {"torque_Nm": 0.8001}, True)
    assert scoring.decision({"torque_Nm": 0.0}, {"torque_Nm": 1e-4}, False)
    assert not scoring.decision({"torque_Nm": 0.0}, {"torque_Nm": 1.1e-4}, False)
    metrics = {"torque_Nm": 0, "angle_rad": 0, "elbow_Nm": 0, "elbow_low_Nm": 0,
               "elbow_moving_Nm": 0, "invalid_windows": [],
               "errors": {key: {"signed": 0, "within_tolerance": True} for key in scoring.FIELDS}}
    rows = [{"source": source, "present": present, "two": metrics, "three": metrics,
             "meets_torque": True} for source, present, _ in
            itertools.product(study.SOURCES, [True, False], range(12))]
    rows[0]["two"] = {**metrics, "angle_rad": None, "invalid_windows": [{"step": 40}]}
    assert scoring.summarize(rows)["candidate"]
    rows[0]["meets_torque"] = False
    summary = scoring.summarize(rows)
    assert not summary["candidate"]
    assert summary["groups"]["central_with"]["two"]["angle_rad"] is None
    assert summary["groups"]["central_with"]["two"]["invalid_windows"] == 1
