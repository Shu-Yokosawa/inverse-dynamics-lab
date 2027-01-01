import numpy as np
import pinocchio as pin
import pytest

import g1_model
import mpc_study as study


def test_tight_limits_change_actuators_only():
    nominal = g1_model.prepare()
    capped = study.tighten(nominal)
    robot = pin.buildModelFromXML(capped.decode())
    np.testing.assert_array_equal(robot.effortLimit, np.full(7, 5.))
    original = pin.buildModelFromXML(nominal.decode())
    np.testing.assert_array_equal(robot.velocityLimit, original.velocityLimit)
    assert pin.computeTotalMass(robot) == pin.computeTotalMass(original)


@pytest.fixture
def rows():
    return [dict(speed=s, case=c, mode=m, events=[], violations=0, hold=dict(saturation_fraction=0.),
                 motion=dict(saturation_fraction=0., joint_rmse_rad=1. if m == "inverse" else 0.8))
            for s in study.c3.DURATIONS for c in study.inertia_study.cases() for m in study.MODES]


def test_score_requires_complete_runs_and_no_fallback(rows):
    assert study.summarize(rows)["performance_passed"]
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(rows[:-1] + [rows[0]])
    rows[1]["events"].append((10, "invalid"))
    assert not study.summarize(rows)["performance_passed"]


@pytest.mark.parametrize("speed,error,n", [("fast", 0.91, 6), ("fast", 1., 2), ("slow", 1.06, 6)])
def test_regressions_or_too_few_wins_reject(rows, speed, error, n):
    candidates = [r for r in rows if r["speed"] == speed and r["mode"] == "mpc"]
    for row in candidates[:n]:
        row["motion"]["joint_rmse_rad"] = error
    assert not study.summarize(rows)["performance_passed"]


def test_report_is_serializable_with_virtual_failures(tmp_path):
    urdf = g1_model.prepare()
    model = pin.buildModelFromXML(urdf.decode())
    trajectory = tuple(np.zeros((500, 7)) for _ in range(3))
    report = dict(timing_ms={}, setup_ms={})
    stop = study.trial(tmp_path, report, model, urdf, urdf, trajectory, None,
                       "fast", "synthetic", "mpc", "stop")
    assert stop["stopped"] and stop["applied_steps"] == 422 and stop["fallback_count"] == 2
    assert study.loop.fingerprint([report, stop])

    rate = np.pi * study.c3.CYCLES / 0.5
    t = np.maximum(0, np.arange(-250, 250))[:, None] * study.DT
    q = 0.001 * np.sin(rate * t)**2
    dq = 0.001 * rate * np.sin(2 * rate * t)
    ddq = 0.002 * rate**2 * np.cos(2 * rate * t)
    ddq[:250] = 0
    desired = study.control_study.hand_poses(model, q)
    faults = study.trial(tmp_path, report, model, urdf, urdf, (q, dq, ddq), desired,
                         "fast", "synthetic", "mpc", "faults")
    assert not faults["stopped"] and faults["fallback_count"] == 3
    assert study.loop.fingerprint([report, faults])
