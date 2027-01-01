import numpy as np
import pinocchio as pin
import pytest

import control_study
import g1_model
import inverse_study as study


def test_same_path_and_analytic_derivatives():
    slow = study.reference("slow")
    fast = study.reference("fast")
    for order, (a, b) in enumerate(zip(slow, fast, strict=True)):
        np.testing.assert_allclose(a[study.HOLD::2] * 2**order, b[study.HOLD:])
        if order:
            assert np.all(b[:study.HOLD + 1] == 0)
    # The periodic path contains only the fundamental and its second harmonic.
    q, dq, ddq = (v[study.HOLD:] for v in fast)
    w = 2j * np.pi * np.fft.rfftfreq(len(q), study.DT)[:, None]
    for source, derivative in ((q, dq), (dq, ddq)):
        expected = np.fft.irfft(w * np.fft.rfft(source, axis=0), axis=0)
        np.testing.assert_allclose(derivative, expected, atol=1e-10)


def test_positive_phase_for_delayed_motion_and_separate_hold_metrics():
    robot = pin.buildModelFromXML(g1_model.prepare().decode())
    target, dq, _ = study.reference("fast")
    desired = control_study.hand_poses(robot, target)
    obs = dict(q=target.copy(), dq=dq, tau=dq * 0, tau_requested=dq * 0)
    motion = target[study.HOLD:]
    obs["q"][study.HOLD:] = np.roll(motion, 4, axis=0)
    obs["tau_requested"][0] = 50
    result = study.metrics(robot, obs, target, desired)
    assert study.loop.fingerprint(result)
    np.testing.assert_allclose(result["motion"]["phase_lag_rad"], 8*np.pi*study.CYCLES/len(motion))
    assert result["hold"]["joint_rmse_rad"] == 0
    assert result["hold"]["saturation_fraction"] == 1/study.HOLD
    assert result["motion"]["saturation_fraction"] == 0
    obs["tau"][0, -1] = 6
    with pytest.raises(ValueError, match="limits"):
        study.metrics(robot, obs, target, desired)


@pytest.fixture
def rows():
    return [dict(speed=s, case=c, mode=m, violations=0,
                 hold=dict(saturation_fraction=0),
                 motion=dict(saturation_fraction=0, joint_rmse_rad=0.1 if m == "inverse_identified" else 1.))
            for s in study.DURATIONS for m in study.MODES for c in study.inertia_study.cases()]


def test_accept_only_complete_paired_runs(rows):
    assert study.summarize(rows)["passed"]
    with pytest.raises(ValueError, match="duplicated"):
        study.summarize(rows[:-1] + [rows[0]])
    rows[-1]["hold"]["saturation_fraction"] = 0.01
    assert not study.summarize(rows)["passed"]


@pytest.mark.parametrize("baseline", study.BASELINES)
def test_both_fast_comparisons_require_mean_reduction_and_five_wins(rows, baseline):
    group = [r["motion"] for r in rows if r["speed"] == "fast" and r["mode"] == baseline]
    for item in group:
        item["joint_rmse_rad"] = 0.12
    assert not study.summarize(rows)["passed"]
    for i, item in enumerate(group):
        item["joint_rmse_rad"] = 0.05 if i < 2 else 1.
    assert not study.summarize(rows)["passed"]


def test_slow_regression_rejects_candidate(rows):
    for row in rows:
        if row["speed"] == "slow" and row["mode"] == "inverse_identified":
            row["motion"]["joint_rmse_rad"] = 1.06
    assert not study.summarize(rows)["passed"]
