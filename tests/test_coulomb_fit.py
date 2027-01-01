import json

import numpy as np
import pinocchio as pin
import pytest

import coulomb_fit
import excitation
import g1_model


URDF = g1_model.prepare()


def synthetic(speed, mass=0.09, viscosity=0.04, coulomb=0.025):
    robot = pin.buildModelFromXML(excitation.with_payload(URDF, mass).decode())
    data = robot.createData()
    time = 0.002 * (12 + np.arange(len(speed)))
    dq = np.zeros((len(time), 7))
    dq[:, 3] = speed
    q = np.cumsum(dq, axis=0) * 0.002
    ddq = np.gradient(dq, 0.002, axis=0)
    tau = np.array([pin.rnea(robot, data, *state).copy() for state in zip(q, dq, ddq)])
    tau[:, 3] += viscosity * dq[:, 3] + coulomb * np.tanh(dq[:, 3] / 0.05)
    return dict(time=time, q=q, dq=dq, ddq=ddq, tau=tau)


def test_recover_three_parameters_and_count_signs_across_trials():
    speeds = np.array([0, 0.05, 0.12, 0.25, 0.4, 0.6, 0.7])
    trials = [synthetic(speeds), synthetic(-speeds)]
    result = coulomb_fit.fit_case(URDF, trials)
    json.dumps(result, allow_nan=False)
    assert result["three"] == pytest.approx(
        {"mass_kg": 0.09, "viscosity_Nms": 0.04, "coulomb_Nm": 0.025}, abs=1e-10)
    assert result["two"]["coulomb_Nm"] == 0.0
    assert result["two"]["viscosity_Nms"] > 0.04
    diag = result["diagnostics"]
    assert diag["rank"] == 3 and diag["condition"] <= 100
    assert diag["positive_count"] == diag["negative_count"] == 5
    assert diag["low_speed_count"] == 4
    assert min(diag["signal_rms_Nm"]) > diag["threshold_Nm"]
    assert len(diag["singular_values"]) == 3
    col = np.tanh(speeds / 0.05)
    cosine = (speeds @ col) / (np.linalg.norm(speeds) * np.linalg.norm(col))
    assert diag["friction_cosine"] == pytest.approx(cosine)


def test_both_fits_keep_zero_and_nonnegative_parameters():
    obs = synthetic(np.linspace(-0.3, 0.3, 41), mass=0, viscosity=0, coulomb=-0.02)
    result = coulomb_fit.fit_case(URDF, [obs])
    for key in ("two", "three"):
        assert result[key]["coulomb_Nm"] == 0.0
        assert all(type(x) is float and x >= 0 for x in result[key].values())


@pytest.mark.parametrize("speed,reason", [
    ([-0.05, 0.05, 0.5], "speeds"),
    ([-0.3, 0.3, -0.3, 0.3], "rank"),
    ([-0.3, 0.3, -0.3001, 0.3001], "condition"),
])
def test_reject_unidentifiable_friction(speed, reason):
    with pytest.raises(ValueError, match=reason):
        coulomb_fit.fit_case(URDF, [synthetic(speed)])


def test_reject_weak_mass_column(monkeypatch):
    obs = synthetic([-0.15, 0.35, 0.6])
    matrix, target = excitation.regression(URDF, obs)
    matrix[:, 0] *= 1e-15
    monkeypatch.setattr(excitation, "regression", lambda *_: (matrix, target))
    with pytest.raises(ValueError, match="weak"):
        coulomb_fit.fit_case(URDF, [obs])


def test_reject_malformed_training_data():
    obs = synthetic([-0.15, 0.35, 0.6])
    for trials in [[], [{**obs, "q": obs["q"][:, :-1]}], [{**obs, "time": obs["time"] * 2}],
                   [{**obs, "tau": np.full_like(obs["tau"], np.inf)}], [{**obs, "other": 1}]]:
        with pytest.raises(ValueError):
            coulomb_fit.fit_case(URDF, trials)
