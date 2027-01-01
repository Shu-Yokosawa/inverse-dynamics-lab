import time

import numpy as np
import pytest

import bimanual_fit
import bimanual_model
import bimanual_study as study
import bimanual_trial as trial
import com_study


NOMINAL = bimanual_model.prepare()


def test_separate_training_process_uses_static_observations(tmp_path):
    masses = [0.07, 0.15]
    row = study.train(tmp_path, NOMINAL, trial.loaded(NOMINAL, masses), time.monotonic() + 30)
    np.testing.assert_allclose(row["mass_kg"], masses, atol=1e-8, rtol=0)
    with np.load(tmp_path / "static.npz") as obs:
        assert set(obs.files) == {"q", "tau", "names"}
        with pytest.raises(ValueError, match="order"):
            bimanual_fit.fit(NOMINAL, obs["names"][::-1], obs["q"], obs["tau"])
        with pytest.raises(ValueError, match="finite"):
            bimanual_fit.fit(NOMINAL, obs["names"], obs["q"], obs["tau"] * np.nan)


def test_unloaded_is_resolved_as_zero():
    q = np.column_stack((com_study.POSES * trial.MIRROR, com_study.POSES))
    tau = com_study.holding_torque(NOMINAL, q)
    assert bimanual_fit.fit(NOMINAL, bimanual_model.names(), q, tau) == [0., 0.]


def test_both_uses_same_individual_commands_and_holds_other_arm():
    both = trial.reference("both")
    for side, axes in trial.AXES.items():
        other = slice(7, 14) if side == "left" else slice(0, 7)
        single = trial.reference(side)
        for a, b in zip(single, both, strict=True):
            np.testing.assert_array_equal(a[:, axes], b[:, axes])
            assert not np.diff(a[:, other], axis=0).any()
        assert np.all(np.ptp(single[0][:, axes], axis=0) > 0.05)
        assert not single[1][:, other].any() and not single[2][:, other].any()


def test_independent_torque_predictions_and_fault_injections():
    masses = [0.09, 0.]
    model = trial.loaded(NOMINAL, masses)
    single = {s: trial.loaded(bimanual_model.prepare(s), masses) for s in trial.SIDES}
    targets = tuple(x[250:320] for x in trial.reference("both"))
    obs = trial.simulate(model, model, targets)
    expected = study.predict(model, obs)
    np.testing.assert_allclose(expected, study.inverse(model, obs), rtol=0, atol=study.TORQUE_TOL)
    for s, axes in trial.AXES.items():
        np.testing.assert_allclose(expected[:, axes], study.predict(single[s], obs, axes),
                                   rtol=0, atol=study.TORQUE_TOL)
    faults = study.faults(model, trial.loaded(NOMINAL, masses[::-1]), obs)
    assert len(faults) == 5 and min(faults.values()) > study.TORQUE_TOL
    with pytest.raises(ValueError, match="undetected"):
        study.faults(model, model, obs)
    with pytest.raises(ValueError, match="order"):
        study.predict(model, {**obs, "names": np.roll(obs["names"], 7)})


def test_failed_independence_and_incomplete_matrix_rejected():
    rows = [dict(load=load, motion=motion, nominal_rmse_Nm=1., fitted_rmse_Nm=0.,
                 engine_max_Nm=0., single_max_Nm=0., applied_max_Nm=0.)
            for load in study.LOADS for motion in study.MOTIONS]
    training = {k: {"mass_kg": v} for k, v in study.LOADS.items()}
    trials = {(load, motion): {"q": np.zeros((2, 14)), "tau": np.repeat([v], 7, axis=1)}
              for load, v in study.LOADS.items() for motion in study.MOTIONS}
    comparisons = study.independence(trials)
    assert study.summarize(rows, comparisons, training)["passed"]
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(rows[:-1], comparisons, training)
    trials["left", "both"]["tau"][0, 7] = 1.
    assert not study.summarize(rows, study.independence(trials), training)["passed"]
    rows[-1]["fitted_rmse_Nm"] = 1.
    assert not study.summarize(rows, comparisons, training)["passed"]
