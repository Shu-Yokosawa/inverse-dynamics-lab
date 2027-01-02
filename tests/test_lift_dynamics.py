import numpy as np
import pytest

import lift_dynamics as lift


def test_quintic_and_stationary_support():
    assert lift._reference(0.25) == (0., 0., 0.)
    assert lift._reference(1.45) == (0.12, 0., 0.)
    assert lift._reference(0.85) == pytest.approx((0.06, 0.1875, 0.))
    data = lift.simulate(0.83, 0.5, "none", "height")
    np.testing.assert_allclose(data["time"], np.linspace(0, 2, 1001))
    np.testing.assert_array_equal(data["target"][:126], 0.)
    np.testing.assert_array_equal(data["target"][725:], 0.12)
    for name in ("z", "v", "theta", "omega"):
        assert data[name].shape == (1001,)
        np.testing.assert_array_equal(data[name][:126], 0.)
    np.testing.assert_array_equal(data["theta"], 0.)
    np.testing.assert_allclose(data["requested"][:126], 1.962)
    np.testing.assert_array_equal(data["down"], 0.)
    assert data["z"][-1] == pytest.approx(0.12, abs=1e-5)
    assert data["control_ns"].shape == (1000,)
    assert data["control_ns"].dtype == np.int64
    assert np.all(data["control_ns"] >= 0)


def test_left_push_is_not_anticipated_and_raises_right_end():
    span, f = 0.83, 0.38
    quiet = lift.simulate(span, f, "none", "coordinated")
    pushed = lift.simulate(span, f, "left", "coordinated")
    down = np.zeros((1000, 2))
    down[425:465, 0] = 0.30
    np.testing.assert_array_equal(pushed["down"], down)
    np.testing.assert_array_equal(pushed["requested"][:426], quiet["requested"][:426])
    dv = -0.30 * 0.002 / 0.40
    dw = -dv / ((1 - f) * span)
    for key, diff in (("v", dv), ("omega", dw), ("z", dv * 0.002), ("theta", dw * 0.002)):
        assert pushed[key][426] - quiet[key][426] == pytest.approx(diff)
    # The next command transfers support to the left to oppose the rotation.
    cmd = pushed["requested"][426]
    assert cmd[0] > (1 - f) * cmd.sum()


@pytest.mark.parametrize("mode", ["height", "coordinated"])
def test_mirrored_loads_and_angle_feedback(mode):
    left = lift.simulate(0.83, 0.38, "left", mode)
    right = lift.simulate(0.83, 0.62, "right", mode)
    for key in ("requested", "applied", "down"):
        np.testing.assert_allclose(left[key], right[key][:, ::-1], atol=1e-12)
    for key in ("z", "v"):
        np.testing.assert_allclose(left[key], right[key], atol=1e-12)
    for key in ("theta", "omega"):
        np.testing.assert_allclose(left[key], -right[key], atol=1e-12)
    assert right["theta"][465] < 0
    if mode == "height":
        assert right["omega"][-1] == pytest.approx(right["omega"][465])
    else:
        assert abs(right["theta"][-1]) < 1e-6


def test_limits_and_discrete_equations_use_applied_forces():
    # A very light left endpoint drives the right support into saturation.
    f, span = 0.995, 0.57
    log = lift.simulate(span, f, "left", "height")
    assert log["requested"].max() > 4.
    np.testing.assert_array_equal(log["applied"], np.clip(log["requested"], 0., 4.))
    _, raw, clipped = lift._control(0., 0., 0., 1., 0., 0.5, 0.1, "coordinated")
    assert raw[0] > 4 and raw[1] < 0
    assert clipped == (4., 0.)
    p, q = (log["applied"] - log["down"]).T
    moment = span * np.cos(log["theta"][:-1]) * ((1 - f) * q - f * p)
    inertia = 0.4 * span**2 * f * (1 - f)
    for coord, vel, accel in (("z", "v", (p + q) / 0.4 - 9.81),
                              ("theta", "omega", moment / inertia)):
        np.testing.assert_allclose(np.diff(log[vel]), 0.002 * accel, atol=1e-12)
        np.testing.assert_allclose(np.diff(log[coord]), 0.002 * log[vel][1:], atol=1e-12)


@pytest.mark.parametrize("args", [
    (0, 0.5, "none", "height"), (-1, 0.5, "none", "height"),
    (1, 0, "none", "height"), (1, 1, "none", "height"),
    (np.inf, 0.5, "none", "height"), (1, np.nan, "none", "height"),
    (1, 0.5, "both", "height"), (1, 0.5, "none", "other"),
])
def test_reject_invalid_parameters(args):
    with pytest.raises(ValueError):
        lift.simulate(*args)
