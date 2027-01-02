import time
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
import pytest

import bimanual_fit
import bimanual_study as study
import bimanual_trial as trial
import openarm_payload as oa


@pytest.fixture(scope="module")
def config():
    return oa.setup()


def test_tcp_frames_limits_and_seven_axis_models(config):
    root = ET.fromstring(config.models["both"])
    robot = pin.buildModelFromXML(config.models["both"].decode())
    for side, sign in zip(trial.SIDES, (-1, 1), strict=True):
        axes = trial.AXES[side]
        robot7 = pin.buildModelFromXML(config.models[side].decode())
        assert robot7.nv == 7 and list(robot7.names)[1:] == config.names[axes]
        np.testing.assert_array_equal(robot7.lowerPositionLimit, robot.lowerPositionLimit[axes])
        np.testing.assert_array_equal(robot7.upperPositionLimit, robot.upperPositionLimit[axes])
        joint = root.find(f"joint[@name='openarm_{side}_joint7']")
        assert joint.find("axis").get("xyz") == f"0 {sign} 0"
    np.testing.assert_allclose(robot.lowerPositionLimit[:2], -robot.upperPositionLimit[7:9])
    assert config.offset == (0., 0., 0.)
    assert config.frames == ("openarm_left_hand_tcp", "openarm_right_hand_tcp")


def test_trajectory_and_static_split(config):
    robot = pin.buildModelFromXML(config.models["both"].decode())
    q, dq, ddq = config.targets["both"]
    assert len(q) == 1250 and config.poses.shape == (8, 14)
    np.testing.assert_array_equal(q[0], (robot.lowerPositionLimit + robot.upperPositionLimit) / 2)
    assert not dq[:251].any() and not ddq[:251].any()
    assert np.all(np.ptp(q, axis=0) > 0.1)
    assert not np.any(np.all(q[:, None] == config.poses, axis=2))
    for side, axes in trial.AXES.items():
        held = trial.AXES["right" if side == "left" else "left"]
        for single, both in zip(config.targets[side], config.targets["both"], strict=True):
            np.testing.assert_array_equal(single[:, axes], both[:, axes])
            assert not np.diff(single[:, held], axis=0).any()
    np.testing.assert_allclose((q[2:] - q[:-2]) / (2 * oa.DT), dq[1:-1], atol=1e-4)
    np.testing.assert_allclose((dq[2:] - dq[:-2]) / (2 * oa.DT), ddq[1:-1], atol=1e-3)


def test_separate_estimator_and_reversed_mounts(tmp_path, config):
    nominal = config.models["both"]
    masses = [0.065, 0.095]
    loaded = config.loaded("both", masses)
    fitted = study.train(tmp_path, nominal, loaded, time.monotonic() + 30, setup=config)
    np.testing.assert_allclose(fitted["mass_kg"], masses, atol=1e-8, rtol=0)
    with np.load(tmp_path / "static.npz") as obs:
        assert set(obs.files) == {"names", "q", "tau"}
        with pytest.raises(ValueError, match="wrist"):
            bimanual_fit.fit(nominal, obs["names"], obs["q"], obs["tau"],
                             frames=config.frames[::-1], offset=config.offset)


def test_dynamic_predictions_and_wrong_attachment(config):
    masses = [0.065, 0.095]
    nominal = config.models["both"]
    plant = config.loaded("both", masses)
    targets = tuple(values[:330] for values in config.targets["both"])
    obs = trial.simulate(plant, plant, targets, names=config.names, kp=config.kp, kd=config.kd)
    singles = {s: config.loaded(s, masses) for s in trial.SIDES}
    row = study.evaluate(nominal, plant, plant, singles, obs, targets[0], detailed=True)
    assert row["single_max_Nm"] < 1e-6 and row["motion_fitted_Nm"] < row["motion_nominal_Nm"]
    assert not any(row["clipped_by_axis"])
    wrong = config.loaded("both", masses[::-1])
    assert len(study.faults(plant, wrong, obs)) == 5


def test_detailed_gate_checks_motion_clips_and_other_arm():
    rows = [dict(load=load, motion=motion, nominal_rmse_Nm=1., fitted_rmse_Nm=0.,
                 motion_nominal_Nm=1., motion_fitted_Nm=0., clipped_steps=0,
                 engine_max_Nm=0., single_max_Nm=0., applied_max_Nm=0.)
            for load in study.LOADS for motion in study.MOTIONS]
    training = {k: {"mass_kg": v} for k, v in study.LOADS.items()}
    trials = {(load, motion): {"q": np.zeros((2, 14)), "tau": np.repeat([v], 7, axis=1)}
              for load, v in study.LOADS.items() for motion in study.MOTIONS}

    def passed():
        return study.summarize(rows, study.independence(trials, detailed=True),
                               training, detailed=True)["passed"]

    assert passed()
    rows[-1]["motion_fitted_Nm"] = 1.
    assert not passed()
    rows[-1].update(motion_fitted_Nm=0., clipped_steps=1)
    assert not passed()
    rows[-1]["clipped_steps"] = 0
    trials["left", "right"]["q"][0, 7] = 1e-5
    assert not passed()
