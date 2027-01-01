import numpy as np
import pytest

from observation import CONDITIONS, METHODS, reconstruct


def trial(n=300):
    time = np.arange(n) * 0.002
    t = time[:, None]
    axes = np.arange(1.0, 8.0)
    return {"time": time, "q": t**4 * axes / 4, "dq": t**3 * axes,
            "tau": t * axes + 1}


@pytest.mark.parametrize("method", METHODS)
def test_velocity_and_derivative_of_cubic(method):
    obs = trial()
    result = reconstruct(obs, "clean", method, np.random.default_rng(1))
    assert set(result) == {"time", "q", "dq", "ddq", "tau"}
    for key in ("time", "q", "tau"):
        np.testing.assert_array_equal(result[key], obs[key][12:-12])
    np.testing.assert_allclose(result["dq"], obs["dq"][12:-12], atol=1e-13, rtol=0)
    # Central differencing t³ adds a known dt² term; the cubic fit is exact.
    offset = 0.002**2 if method == "central" else 0
    expected = (3 * result["time"][:, None]**2 + offset) * np.arange(1, 8)
    np.testing.assert_allclose(result["ddq"], expected, atol=1e-11, rtol=0)


@pytest.mark.parametrize("condition", CONDITIONS)
def test_paired_methods_share_centers_and_random_draws(condition):
    obs = trial()
    for values in obs.values():
        values.flags.writeable = False
    rng = np.random.default_rng(42)
    lag = {"delay_1": 1, "delay_3": 3}.get(condition, 0)
    centers = np.arange(lag + 12, len(obs["time"]) - 12)
    dq = obs["dq"]
    if condition.startswith("drop"):
        missing = rng.random(len(dq)) < (0.01 if condition == "drop_01" else 0.05)
        centers = np.array([i for i in centers if not missing[i - 12:i + 13].any()])
    elif condition.startswith("noise"):
        sigma = 0.01 if condition == "noise_001" else 0.05
        dq = dq + rng.normal(0, sigma, dq.shape)
    next_draw = rng.random()
    for method in METHODS:
        paired = np.random.default_rng(42)
        result = reconstruct(obs, condition, method, paired)
        assert paired.random() == next_draw
        np.testing.assert_array_equal(result["time"], obs["time"][centers])
        np.testing.assert_array_equal(result["q"], obs["q"][centers])
        np.testing.assert_array_equal(result["tau"], obs["tau"][centers - lag])
        if method == "central":
            np.testing.assert_array_equal(result["dq"], dq[centers])
        else:
            # Independent local least-squares check, including the noisy samples.
            i = centers[0]
            fit = np.polynomial.polynomial.polyfit(
                np.arange(-12, 13) * 0.002, dq[i - 12:i + 13], 3)
            np.testing.assert_allclose(result["dq"][0], fit[0], atol=1e-12)
            np.testing.assert_allclose(result["ddq"][0], fit[1], atol=1e-12)


def test_reject_invalid_or_incomplete_input():
    obs = trial()
    for invalid in [
        {**obs, "ddq": obs["dq"]}, {**obs, "q": obs["q"][:, :-1]},
        {**obs, "tau": obs["tau"].astype(np.float32)}, {**obs, "dq": obs["dq"] * np.nan},
        {**obs, "time": obs["time"] * 2}, trial(24),
    ]:
        with pytest.raises(ValueError):
            reconstruct(invalid, "clean", "central", np.random.default_rng(0))
    for condition in ("delay_1", "drop_05"):
        with pytest.raises(ValueError, match="no complete"):
            reconstruct(trial(25), condition, "savgol", np.random.default_rng(0))
    for condition, method in [("unknown", "central"), ("clean", "unknown")]:
        with pytest.raises(ValueError):
            reconstruct(obs, condition, method, np.random.default_rng(0))
