import mujoco as mj
import numpy as np
import pytest

import openarm_model
import shared_support as support


POINTS = np.array([[0.1, 0.2, 0.6], [0.4, 0.6, 0.6]])


def test_world_axis_force_split_internal_load_and_moment_signs():
    hands = support.forces(POINTS, 0.25, 5., mass=1.)
    np.testing.assert_allclose(hands, [[3., 4., 7.3575], [-3., -4., 2.4525]])
    np.testing.assert_allclose(support.wrench(POINTS, 0.25, hands, mass=1.), 0., atol=1e-14)
    # Trading 1 N of vertical support from left to right keeps net force zero,
    # but leaves (point_right - point_left) × [0,0,1] about the COM.
    hands[:, 2] += [-1., 1.]
    force, moment = support.wrench(POINTS, 0.25, hands, mass=1.)
    np.testing.assert_allclose(force, 0., atol=1e-14)
    np.testing.assert_allclose(moment, [0.4, -0.3, 0.], atol=1e-14)


def test_support_at_one_end_and_reversed_forces():
    hands = support.forces(POINTS, 1., 0.)
    np.testing.assert_allclose(hands, [[0, 0, 0], [0, 0, 3.924]])
    force, _ = support.wrench(POINTS, 1., -hands)
    np.testing.assert_allclose(force, [0, 0, -7.848])
    _, moment = support.wrench(POINTS, 1., hands[::-1])
    assert np.linalg.norm(moment) > 1


@pytest.fixture(scope="module")
def state():
    return support.setup()


def test_midpoint_order_limits_and_fused_tcps(state):
    assert [state.model.joint(i).name for i in range(14)] == openarm_model.NAMES
    np.testing.assert_array_equal(state.q, state.model.jnt_range.mean(axis=1))
    np.testing.assert_array_equal(state.effort, [40, 40, 27, 27, 7, 7, 7] * 2)
    assert state.points.shape == (2, 3)
    assert state.points[0, 1] > 0 > state.points[1, 1]
    assert state.points[0, 2] == pytest.approx(state.points[1, 2], abs=1e-10)
    np.testing.assert_allclose(state.points, state.mj_points, atol=1e-9, rtol=0)
    for wrist, point in zip(state.wrists, state.mj_points):
        assert np.linalg.norm(point - state.data.xpos[wrist]) == pytest.approx(0.1801)


def test_reaction_at_tcp_balances_static_torques_in_forward_dynamics(state):
    # Deliberately asymmetric test forces, independent of the support scenarios.
    hands = np.array([[0.25, -0.8, 3.1], [-0.1, 1.2, 0.55]])
    pin_tau, mj_tau = support.torques(state, hands)
    np.testing.assert_allclose(pin_tau, mj_tau, rtol=0, atol=1e-9)
    assert np.all(np.abs(pin_tau) < state.effort)
    data = mj.MjData(state.model)
    data.qpos[:] = state.q
    mj.mj_forward(state.model, data)
    # Unlike mj_applyFT, xfrc_applied expects moments about each body's COM.
    for wrist, point, hand in zip(state.wrists, state.points, hands):
        data.xfrc_applied[wrist, :3] = -hand
        data.xfrc_applied[wrist, 3:] = np.cross(point - data.xipos[wrist], -hand)
    data.qfrc_applied[:] = pin_tau
    mj.mj_forward(state.model, data)
    np.testing.assert_allclose(data.qacc, 0., atol=1e-8)


def test_left_force_does_not_change_right_torque_or_hide_excess(state):
    baseline = support.torques(state, np.zeros((2, 3)))
    loaded = support.torques(state, [[0, 0, 1000], [0, 0, 0]])
    for rest, torque in zip(baseline, loaded):
        assert np.any(np.abs(torque[:7]) > state.effort[:7])
        np.testing.assert_array_equal(rest[7:], torque[7:])
    with pytest.raises(ValueError):
        support.torques(state, np.full((2, 3), np.nan))


def test_reject_joint_and_tcp_frame_mismatch(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(openarm_model, "NAMES", openarm_model.NAMES[::-1])
        with pytest.raises(ValueError, match="order|left then right"):
            support.setup()
    monkeypatch.setattr(support, "tcp_offset", lambda *_: (np.zeros(3), np.eye(3)))
    with pytest.raises(ValueError, match="TCP"):
        support.setup()


@pytest.mark.parametrize("args", [
    (POINTS, -0.01, 1), (POINTS, 1.01, 1), (POINTS, 0.5, -1),
    (POINTS, 0.5, np.inf), (POINTS, 0.5, 1, 0), (POINTS, np.nan, 1),
    (np.zeros((2, 3)), 0.5, 1), (np.full((2, 3), np.nan), 0.5, 1),
    ([[0, 0, 0], [1, 0, 1]], 0.5, 1),
])
def test_reject_invalid_geometry_or_load(args):
    with pytest.raises(ValueError):
        support.forces(*args)
