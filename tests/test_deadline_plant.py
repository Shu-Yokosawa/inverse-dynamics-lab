import mujoco as mj
import numpy as np
import pinocchio as pin
import pytest

from deadline_plant import PERIOD_NS, Plant
from g1_model import prepare


URDF = prepare()
Q0 = np.linspace(-0.2, 0.4, 7)
ZERO = np.zeros(7)


@pytest.mark.parametrize("delay", [0, 1, 731_005, PERIOD_NS - 1, PERIOD_NS])
def test_switch_matches_independent_semi_implicit_steps(delay):
    plant = Plant(URDF, Q0)
    previous = np.linspace(-0.2, 0.1, 7)
    current = -previous
    plant.advance(previous, current, delay)

    robot = pin.buildModelFromXML(URDF.decode())
    data = robot.createData()
    q, dq = Q0.copy(), ZERO.copy()
    for duration, torque in [(delay, previous), (PERIOD_NS - delay, current)]:
        dt = duration / 1e9
        dq += dt * pin.aba(robot, data, q, dq, torque)
        q += dt * dq
    observed_q, observed_dq = plant.observe()
    np.testing.assert_allclose(observed_q, q, rtol=0, atol=1e-13)
    np.testing.assert_allclose(observed_dq, dq, rtol=0, atol=1e-12)
    assert plant.time_ns == PERIOD_NS and plant.data.time == 0.002


def test_clock_and_observations_do_not_accumulate_errors():
    plant = Plant(URDF, Q0)
    q, dq = plant.observe()
    q[:] = dq[:] = np.nan
    mj.mj_forward(plant.model, plant.data)
    hold = plant.data.qfrc_bias.copy()
    for i in range(123):
        plant.advance(hold, hold, (734_291 * i) % PERIOD_NS)
        assert plant.time_ns == (i + 1) * PERIOD_NS
        assert plant.data.time == plant.time_ns / 1e9
    np.testing.assert_allclose(plant.observe(), [Q0, ZERO], atol=1e-12)


def test_reject_bad_input_before_any_integration():
    plant = Plant(URDF, Q0)
    for delay in [-1, 0.5, True, PERIOD_NS + 1]:
        with pytest.raises(ValueError, match="delay"):
            plant.advance(ZERO, ZERO, delay)
    for bad in [np.ones(6), np.full(7, np.nan), np.full(7, 5.01)]:
        with pytest.raises(ValueError):
            plant.advance(bad, ZERO, 1)
        with pytest.raises(ValueError):
            plant.advance(ZERO, bad, 1)
    assert plant.time_ns == 0
    np.testing.assert_array_equal(plant.observe(), [Q0, ZERO])


@pytest.mark.parametrize("segment", [1, 2])
@pytest.mark.parametrize("fault,reason", [
    ("position", "position"), ("velocity", "velocity"), ("warning", "warning"),
    ("contact", "contact"), ("nonfinite", "nonfinite"),
])
def test_each_segment_detects_faults(monkeypatch, segment, fault, reason):
    plant = Plant(URDF, Q0)
    advance = mj.mj_step2
    calls = 0

    def inject(model, data):
        nonlocal calls
        advance(model, data)
        calls += 1
        if calls == segment:
            if fault == "position":
                data.qpos[0] = 4.0
            elif fault == "velocity":
                data.qvel[0] = 40.0
            elif fault == "warning":
                data.warning.number[0] = 1
            elif fault == "contact":
                data.ncon = 1
            else:
                data.qacc[0] = np.nan

    monkeypatch.setattr(mj, "mj_step2", inject)
    with pytest.raises(ValueError, match=reason):
        plant.advance(ZERO, ZERO, 1_000_000)
    assert calls == segment
