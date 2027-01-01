from functools import partial

import mujoco as mj
import numpy as np
import pinocchio as pin
import pytest

import g1_model
import mit_control
import pid_trial
from inverse_control import controller


URDF = g1_model.prepare()
LIMITS = np.array([25, 25, 25, 25, 25, 5, 5])


@pytest.fixture
def model():
    return mj.MjModel.from_xml_string(URDF.decode())


def test_stationary_command_matches_gravity_once(model):
    zero = np.zeros(7)
    q = np.linspace(-0.3, 0.5, 7)
    gravity = mit_control.controller(model, 0.002, LIMITS)
    inverse = controller(model, 0.002, LIMITS, zero[None, :])
    np.testing.assert_allclose(inverse(q, zero, q, zero), gravity(q, zero, q, zero),
                               rtol=0, atol=1e-12)


def test_inverse_uses_targets_in_order_and_clips_only_after_pd(model):
    robot = pin.buildModelFromXML(URDF.decode())
    target = np.linspace(0.1, 0.7, 7)
    velocity = np.linspace(-0.9, 1.5, 7)
    accel = np.array([np.arange(1.0, 8.0), -np.arange(1.0, 8.0)])
    command = controller(model, 0.002, LIMITS, accel)
    for ddq, error in zip(accel, (0.01, -0.5)):
        q = target + error
        dq = velocity - 0.02
        feedforward = pin.rnea(robot, robot.createData(), target, velocity, ddq)
        expected = feedforward + pid_trial.KP * (target - q) + pid_trial.KD * (velocity - dq)
        requested, applied = command(q, dq, target, velocity)
        np.testing.assert_allclose(requested, expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(applied, np.clip(expected, -LIMITS, LIMITS), rtol=0, atol=1e-12)
    assert np.any(applied != requested)
    with pytest.raises(ValueError, match="exhausted"):
        command(q, dq, target, velocity)


def test_trial_consumes_one_acceleration_per_step():
    targets = np.zeros((4, 7))
    accelerations = np.ones_like(targets)
    trial = pid_trial.simulate(URDF, URDF, 0, targets, targets, 0.002,
                               controller_factory=partial(controller, ddq_ref=accelerations))
    np.testing.assert_allclose(trial["ddq"][0], accelerations[0], atol=1e-10, rtol=0)


@pytest.mark.parametrize("bad", [
    np.empty((0, 7)), np.zeros((3, 6)), np.zeros(7), np.full((2, 7), np.nan),
    np.full((1, 7), np.inf), np.zeros((2, 7), dtype=bool),
])
def test_reject_invalid_accelerations(model, bad):
    with pytest.raises(ValueError, match="acceleration"):
        controller(model, 0.002, LIMITS, bad)


def test_invalid_input_does_not_advance_target(model):
    q = np.zeros(7)
    command = controller(model, 0.002, LIMITS, np.zeros((1, 7)))
    with pytest.raises(ValueError, match="target"):
        command(q, q, q, [0.0])
    with pytest.raises(ValueError, match="nonfinite"):
        command(np.full(7, np.nan), q, q, q)
    command(q, q, q, q)
