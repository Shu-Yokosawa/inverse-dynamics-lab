import csv
import io

import numpy as np
import pytest

import g1_model
import replay_limits as limits


@pytest.fixture(scope="module")
def arm():
    urdf = g1_model.prepare()
    with (g1_model.MODEL / "right_arm.csv").open() as f:
        speeds = {row["joint"]: float(row["velocity"]) for row in csv.DictReader(f)}
    return urdf, speeds


def observations():
    n = 2 * limits.WIDTH
    obs = {name: np.zeros((n, 7)) for name in ("q", "dq", "tau")}
    obs["time"] = np.arange(n) * limits.DT
    obs["tau"][:, 1] = np.arange(n) / n
    obs["q"][limits.WIDTH, 3] = 0.5
    obs["dq"][limits.WIDTH, 3] = 0.3
    return obs


@pytest.mark.parametrize("parts", [1, 2])
def test_first_crossing_clock_and_reset(arm, parts, monkeypatch):
    urdf, speeds = arm
    obs = observations()
    calls = []

    def advance(model, data):
        calls.append(data.qfrc_applied.copy())
        assert model.opt.timestep == 0.002 / parts
        data.qvel[3] += 0.1
        data.qvel[5] = 23  # Speed is diagnostic, never a position stop.
        if len(calls) % 4 == 0:
            data.qpos[4] = model.jnt_range[4, 1] + 0.01
            data.qpos[5] = model.jnt_range[5, 0] - 0.02

    monkeypatch.setattr(limits.mj, "mj_step", advance)
    windows, arrays = limits.trace(urdf, 0.2, obs, speeds, parts)
    assert len(calls) == 8
    for i, window in enumerate(windows):
        start = i * limits.WIDTH
        speed = window["first_speed"]
        assert speed["axes"][0]["speed_limit_rad_s"] == 22
        assert speed["elapsed_s"] == 0.002 / parts
        event = window["failure"]["position"]
        assert event["step"] == start + 3 // parts
        assert event["substep"] == 3 % parts
        assert event["elapsed_s"] == 0.008 / parts
        assert event["time_s"] == pytest.approx(i * 0.5 + 0.008 / parts)
        assert [a["side"] for a in event["axes"]] == ["upper", "lower"]
        assert [a["excess"] for a in event["axes"]] == pytest.approx([0.01, 0.02])
        states = arrays[f"window_{i}"]
        assert states.shape == (5, 2, 7)
        np.testing.assert_array_equal(states[0], [obs["q"][start], obs["dq"][start]])
        for j in range(4):
            applied = calls[i * 4 + j]
            assert applied[1] == obs["tau"][start + j // parts, 1]
            assert applied[3] == pytest.approx(-0.2 * states[j, 1, 3])


def test_reference_replay_and_mismatch(arm):
    urdf, speeds = arm
    obs = observations()
    obs["q"][0, 5] = -1.614
    obs["dq"][0, 5] = -2.0
    windows, arrays = limits.trace(urdf, 0, obs, speeds)
    limits.verify(urdf, 0, obs, windows, arrays)
    assert windows[0]["failure"]["reason"] == "joint_limit"
    windows[0]["failure"]["step"] += 1
    with pytest.raises(ValueError, match="failure steps"):
        limits.verify(urdf, 0, obs, windows, arrays)


def test_complete_replay_compares_pre_step_samples(arm):
    urdf, speeds = arm
    obs = observations()
    model = limits.mj.MjModel.from_xml_string(urdf.decode())
    data = limits.mj.MjData(model)
    limits.mj.mj_forward(model, data)
    obs["q"][:] = obs["dq"][:] = 0
    obs["tau"][:] = data.qfrc_bias
    windows, arrays = limits.trace(urdf, 0, obs, speeds)
    assert all(not w["failure"] for w in windows)
    limits.verify(urdf, 0, obs, windows, arrays)
    arrays["window_0"][1, 0, 1] += 0.01
    with pytest.raises(ValueError, match="trajectory differs"):
        limits.verify(urdf, 0, obs, windows, arrays)


def test_reject_invalid_initial_state_and_divergence(arm, monkeypatch):
    urdf, speeds = arm
    obs = observations()
    obs["dq"][0, 5] = 23
    with pytest.raises(ValueError, match="initial state"):
        limits.trace(urdf, 0, obs, speeds)

    def diverge(model, data):
        data.qpos[0] = np.nan

    monkeypatch.setattr(limits.mj, "mj_step", diverge)
    with pytest.raises(ValueError, match="diverged"):
        limits.trace(urdf, 0, observations(), speeds)


def test_drift_never_averages_survivors_only(tmp_path):
    data = io.BytesIO()
    np.savez(data, q=np.zeros((500, 7)))
    files = {"train/case_0/slow.npz": data.getvalue()}
    # Second window fails exactly at the later snapshot. Exclude the invalid point.
    np.savez(tmp_path / "case_0-slow-nominal.npz",
             window_0=np.ones((251, 2, 7)), window_1=np.ones((101, 2, 7)))
    trial = {"invalid": 1, "speed_exceeded": 0,
             "windows": [{"failure": None}, {"failure": {"step": 349}}]}
    row = {"case": "case_0", "trajectory": "slow", "split": "train", "comparable": False,
           "estimated_terms": "mass", "variants": dict.fromkeys(limits.VARIANTS, trial)}
    result = limits.summarize([row], files, tmp_path)
    assert result["comparable_trials"] == 0
    assert result["diagnostic_wrist_rms_rad"]["mass"] == {"100ms": 1.0, "200ms": None}
