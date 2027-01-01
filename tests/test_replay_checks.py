import json

import numpy as np
import pinocchio as pin
import pytest

import g1_model
import replay_checks as checks
from excitation import with_payload


@pytest.fixture(scope="module")
def synthetic():
    urdf = with_payload(g1_model.prepare(), 0.07)
    robot = pin.buildModelFromXML(urdf.decode())
    data = robot.createData()
    time = np.arange(1250) * 0.002
    ddq = np.cos(time[:, None] * 3.0) * np.linspace(0.1, 0.7, 7)
    dq = np.zeros_like(ddq)
    dq[1:] = np.cumsum(ddq[:-1], axis=0) * 0.002
    q = np.cumsum(dq, axis=0) * 0.002
    q[:, 3] += 0.6
    tau = np.array([pin.rnea(robot, data, *state).copy() for state in zip(q, dq, ddq)])
    tau[:, 3] += 0.08 * dq[:, 3]
    return urdf, dict(time=time, q=q, dq=dq, ddq=ddq, tau=tau)


def test_replay_checks_every_window_and_negative_controls(synthetic, monkeypatch):
    urdf, obs = synthetic
    step = checks.mj.mj_step
    starts = []

    def inspect(model, data):
        starts.append(data.time)
        step(model, data)

    monkeypatch.setattr(checks.mj, "mj_step", inspect)
    result = checks.check_inputs(urdf, 0.08, obs)
    np.testing.assert_array_equal(starts, np.arange(5) * 0.5)
    json.dumps(result, allow_nan=False)
    drag = 0.08 * np.max(np.abs(obs["dq"][:, 3]))
    assert result.pop("no_drag_Nm") == pytest.approx(drag)
    assert result.pop("reversed_drag_Nm") == pytest.approx(2 * drag)
    assert result.pop("reversed_drive_Nm") == pytest.approx(2 * np.max(np.abs(obs["tau"])))
    assert max(result.values()) <= 1e-8


@pytest.mark.parametrize("field", ["time", "q", "dq", "ddq", "tau"])
def test_reject_misaligned_sample(synthetic, field):
    urdf, obs = synthetic
    changed = obs[field].copy()
    changed[501] += 1e-4
    with pytest.raises(ValueError, match="residual"):
        checks.check_inputs(urdf, 0.08, {**obs, field: changed})


def test_reject_invalid_inputs(synthetic):
    urdf, obs = synthetic
    for drag in (-0.01, np.nan, True):
        with pytest.raises(ValueError, match="viscosity"):
            checks.check_inputs(urdf, drag, obs)
    for malformed in (obs["tau"][:-1], np.full_like(obs["tau"], np.inf)):
        with pytest.raises(ValueError, match="tau"):
            checks.check_inputs(urdf, 0.08, {**obs, "tau": malformed})
    with pytest.raises(ValueError, match="inverse_Nm"):
        checks.check_inputs(urdf, 0, obs)
