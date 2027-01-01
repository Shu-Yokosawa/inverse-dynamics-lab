import numpy as np
import pytest

import inertia_trial


def synthetic():
    time = np.arange(60) * 0.002
    axes = np.arange(1.0, 8.0)
    t = time[:, None]
    return dict(time=time, q=t**3 * axes / 3, dq=t**2 * axes, tau=(1 + t) * axes)


def test_differences_share_centers_and_match_euler_timing(tmp_path):
    obs = synthetic()
    # For quadratic velocity, Euler's acceleration at t is (2t + dt) per unit axis.
    axes = np.arange(1.0, 8.0)
    ddq = (2 * obs["time"][:, None] + 0.002) * axes
    np.savez(tmp_path / "input.npz", **obs)
    np.savez(tmp_path / "ideal.npz", **obs, ddq=ddq)
    ideal = inertia_trial.load(tmp_path / "ideal.npz", "ideal")
    central = inertia_trial.load(tmp_path / "input.npz", "central")
    forward = inertia_trial.load(tmp_path / "input.npz", "forward")
    for key, values in obs.items():
        for record in (ideal, central, forward):
            np.testing.assert_array_equal(record[key], values[12:-12])
    np.testing.assert_allclose(forward["ddq"], ideal["ddq"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(central["ddq"], ideal["ddq"] - 0.002 * axes, atol=1e-12, rtol=0)
    for method in ("central", "forward"):
        with pytest.raises(ValueError, match="ddq"):
            inertia_trial.load(tmp_path / "ideal.npz", method)


def test_same_torque_noise_per_seed_case_and_trial(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    obs = synthetic()
    for case in ("case_0", "case_1"):
        folder = tmp_path / "train" / case
        folder.mkdir(parents=True)
        np.savez(folder / "static.npz", q=obs["q"], tau=obs["tau"])
        for name in ("a.npz", "b.npz"):
            np.savez(folder / name, **obs)
    monkeypatch.setattr(inertia_trial.g1_model, "prepare", lambda: b"")
    monkeypatch.setattr(inertia_trial.com_fit, "fit", lambda *_: {"free": {}})
    monkeypatch.setattr(inertia_trial.inertia_fit, "fit", lambda _, payload, trials: {"obs": trials})
    for method in ("central", "forward"):
        cases = inertia_trial.fit_all(method)
        for i in range(2):
            fits = cases[f"case_{i}"]
            assert set(fits) == {method, *(f"noisy_{seed}" for seed in range(5))}
            for seed in range(5):
                for j, record in enumerate(fits[f"noisy_{seed}"]["obs"]):
                    clean = fits[method]["obs"][j]
                    rng = np.random.default_rng([seed, i, j])
                    tau = obs["tau"][12:-12]
                    np.testing.assert_array_equal(clean["tau"], tau)
                    np.testing.assert_array_equal(record["tau"], tau + rng.normal(0, 0.002, tau.shape))
                    for key in ("time", "q", "dq", "ddq"):
                        np.testing.assert_array_equal(record[key], clean[key])
