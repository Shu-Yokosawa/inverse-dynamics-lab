import json
import sys
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

import excitation
import g1_model
import identify
import m1_data
import pid_dataset
import pid_trial
import score
from trial_record import digest


@pytest.fixture(scope="module")
def nominal():
    return g1_model.prepare()


def trial(nominal, mass, drag, name):
    return pid_trial.simulate(excitation.with_payload(nominal, mass), nominal, drag,
                              *pid_dataset.reference(name), m1_data.DT)


@pytest.mark.parametrize("mass,drag", [(0.0, 0.0), (0.001, 0.0), (0.0, 0.001), (0.001, 0.001)])
def test_nonnegative_fit_and_unseen_motion(nominal, mass, drag):
    train = [trial(nominal, mass, drag, name) for name in ("slow", "fast")]
    fit = identify.fit_case(nominal, train)
    estimated = score.parameters(fit)
    assert estimated == pytest.approx((mass, drag), abs=1e-10)
    obs = trial(nominal, mass, drag, "medium")
    result = score.evaluate(nominal, obs, estimated, (mass, drag))
    assert result["status"] == "passed", result
    for key in ("torque_Nm", "angle_rad"):
        metric = result[key]
        assert len(metric["candidate"]["per_joint"]) == 7
        if mass or drag:
            assert metric["improvement"] >= 0.2
        else:
            assert metric["improvement"] is None


def test_static_input_cannot_fit_viscosity(nominal):
    with pytest.raises(ValueError, match="insufficient excitation.*viscosity"):
        identify.fit_case(nominal, [trial(nominal, 0, 0, "static")])


def test_replay_is_open_loop_with_exact_window_resets(nominal):
    obs = trial(nominal, 0, 0, "medium")
    # Disturb only one recorded torque. Feedback/reset inside a window hides the error.
    obs["tau"][100, 3] += 0.02
    error, failures = score.replay(nominal, 0, obs)
    assert not failures
    np.testing.assert_allclose(error[:101], 0, atol=1e-11)
    assert np.linalg.norm(error[249]) > 1e-8
    np.testing.assert_allclose(error[250:], 0, atol=1e-11)


@pytest.mark.parametrize("reason,side,status", [
    ("divergence", "baseline", "held"),
    ("divergence", "candidate", "failed"),
    ("contact_or_constraint", "candidate", "held"),
    ("joint_limit", "candidate", "held"),
    ("joint_limit", "baseline", "held"),
])
def test_invalid_windows_are_not_averaged(nominal, monkeypatch, reason, side, status):
    obs = trial(nominal, 0, 0, "medium")
    valid = (np.zeros_like(obs["q"]), [])
    invalid = (None, [{"window": 2, "step": 600, "reason": reason}])
    results = iter([invalid, valid] if side == "baseline" else [valid, invalid])
    monkeypatch.setattr(score, "replay", lambda *args: next(results))
    result = score.evaluate(nominal, obs, (0, 0), (0, 0))
    assert result["status"] == status
    assert result["angle_rad"]["improvement"] is None
    assert result["angle_rad"]["invalid_windows"][side][0]["reason"] == reason


def test_bad_state_detection():
    model = SimpleNamespace(jnt_range=np.array([[-1, 1]]))
    state = SimpleNamespace(qpos=np.zeros(1), qvel=np.zeros(1), qacc=np.zeros(1),
                            warning=SimpleNamespace(number=np.zeros(1)), ncon=1, nefc=0)
    assert score.check_state(model, state) == "contact_or_constraint"
    state.ncon, state.nefc = 0, 1
    assert score.check_state(model, state) == "contact_or_constraint"
    state.nefc, state.qvel[0] = 0, np.nan
    assert score.check_state(model, state) == "divergence"


def test_zero_parameters_and_floors_use_absolute_error():
    errors = score.parameter_errors((2e-8, 0.098), (0, 0.1))
    assert errors["mass_kg"]["relative"] is None
    assert not errors["mass_kg"]["passed"] and not errors["viscosity_Nms"]["passed"]
    zero = np.zeros((3, 7))
    assert not score.compare_errors(zero, zero + 1e-7)["passed"]
    assert not score.compare_errors(zero + 1, zero + 0.81)["passed"]
    with pytest.raises(ValueError, match="nonnegative"):
        score.parameters({"mass_kg": -1, "viscosity_Nms": 0})


def test_final_report_is_exclusive_and_preserves_failure_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["score.py", str(tmp_path), "delta.json", "--final"])
    monkeypatch.setattr(score, "score", lambda *args: score.rmse(np.full((1, 7), 1e300)))
    assert score.main() == 1
    path = tmp_path / "final-score.json"
    original = path.read_bytes()
    assert "FloatingPointError" in json.loads(original)["error"]
    with pytest.raises(SystemExit):
        score.main()
    assert path.read_bytes() == original


def test_dataset_roundtrip_and_rejections(nominal, tmp_path):
    public, private = tmp_path / "observations", tmp_path / "private"
    private.mkdir()
    pid_dataset.generate(nominal, 42, public, private, small=True)
    hashes = {key: digest(private / key) for key in ("truth.json", "final/index.json", "checks/static.npz")}
    hashes.update({f"{s}/index.json": digest(public / s / "index.json") for s in ("train", "validation")})
    hashes["urdf"] = sha256(nominal).hexdigest()
    manifest = {"id": "demo", "sha256": hashes, "reason": "completed", "small": True}
    pid_dataset.write_json(private / "manifest.json", manifest)
    output = tmp_path / "delta.json"
    fit = identify.fit(public / "train", output)
    assert json.loads(output.read_bytes()) == fit
    validation = score.score(private, output, public / "validation")
    assert validation["status"] == "passed"
    pid_dataset.write_json(private / "validation-score.json", validation)
    assert score.score(private, output)["status"] == "passed"
    pid_dataset.write_json(private / "manifest.json", {**manifest, "repeat_of": "demo"})
    with pytest.raises(ValueError, match="repeated dataset"):
        score.score(private, output)
    pid_dataset.write_json(private / "manifest.json", manifest)
    output.write_bytes(output.read_bytes() + b" ")
    with pytest.raises(ValueError, match="differs from validation"):
        score.score(private, output)
    with pytest.raises(ValueError, match="complete train"):
        identify.fit(public / "validation", tmp_path / "invalid.json")
    fit["train_sha256"] = "0" * 64
    pid_dataset.write_json(output, fit)
    with pytest.raises(ValueError, match="training split"):
        score.score(private, output)
    (public / "train/case_0/fast.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        m1_data.load_split(public / "train", nominal, "train")
