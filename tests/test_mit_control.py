import mujoco as mj
import numpy as np
import pinocchio as pin
import pytest

import g1_model
from mit_control import MitCommand, controller
from pid_trial import KP, KD


def test_saturate_after_combining_all_five_fields():
    # The first axis requests 8 - 2 - 5 = 1 despite a limit of 2.
    ff = np.array([-5, 2, -12, 0, 0, 0, 0])
    cmd = MitCommand(np.full(7, 3), np.ones(7), np.full(7, 4), np.full(7, 2), ff)
    requested, applied = cmd.torque(np.ones(7), np.full(7, 2), np.arange(2, 9))
    np.testing.assert_array_equal(requested, [1, 8, -6, 6, 6, 6, 6])
    np.testing.assert_array_equal(applied, [1, 3, -4, 5, 6, 6, 6])


def test_gravity_uses_measured_angles_and_zero_velocity():
    urdf = g1_model.prepare().decode()
    reference = mj.MjModel.from_xml_string(urdf)
    robot = pin.buildModelFromXML(urdf)
    limits = np.full(7, 5.0)
    pd = controller(None, 0.002, limits)
    compensated = controller(reference, 0.002, limits)
    dq = np.linspace(-1.0, 1.0, 7)
    for q in (np.zeros(7), np.linspace(-0.3, 0.6, 7)):
        target = q + 0.05
        expected = KP * (target - q) + KD * (-dq - dq)
        gravity = pin.computeGeneralizedGravity(robot, robot.createData(), q)
        for command, torque in [(pd, expected), (compensated, expected + gravity)]:
            requested, applied = command(q, dq, target, -dq)
            np.testing.assert_allclose(requested, torque, atol=1e-12, rtol=0)
            np.testing.assert_allclose(applied, np.clip(torque, -limits, limits), atol=1e-12, rtol=0)


@pytest.mark.parametrize("field,bad", [
    ("q_ref", np.zeros(6)), ("dq_ref", np.zeros((7, 1))), ("tau_ff", np.full(7, np.nan)),
    ("kp", -np.ones(7)), ("kd", -np.ones(7)), ("kd", np.full(7, np.inf)),
])
def test_reject_invalid_command(field, bad):
    args = dict.fromkeys(("q_ref", "dq_ref", "kp", "kd", "tau_ff"), np.zeros(7))
    args[field] = bad
    with pytest.raises(ValueError):
        MitCommand(**args)


def test_reject_invalid_state_limits_and_overflow():
    q = np.zeros(7)
    pure_ff = MitCommand(q, q, q, q, np.ones(7))
    for args in [(q, q, q), (q, q, np.full(7, np.inf)), (q, [0], np.ones(7)),
                 (np.full(7, np.nan), q, np.ones(7))]:
        with pytest.raises(ValueError):
            pure_ff.torque(*args)
    with pytest.raises(ValueError, match="nonfinite requested torque"):
        MitCommand(np.full(7, 1e308), q, KP, KD, q).torque(q, q, np.ones(7))
