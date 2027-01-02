from itertools import product

import numpy as np
import pytest

import lift_study as study


@pytest.fixture
def rows():
    trials = []
    for f, d, m in product(study.FRACTIONS, study.DISTURBANCES, study.MODES):
        angle = 0. if d == "none" else (.1 if m == "height" else .02)
        trials.append(dict(fraction=f, disturbance=d, mode=m, height_rmse_m=.001,
                           tilt_rmse_rad=angle, peak_tilt_rad=2*angle, relative_rmse_m=.9*angle,
                           static_force_error_N=0., static_state_error=0., clipped_steps=0,
                           first_push_delta_rad=1e-5 if d == "left" else -1e-5))
    return trials


def test_comparison_by_matched_trial(rows):
    summary = study.summarize(rows)
    assert summary["passed"]
    for value in summary["worst_disturbed_ratio"].values():
        assert value == pytest.approx(.2)
    for bad in (rows[:-1], rows + rows[:1], rows[:-1] + rows[:1]):
        with pytest.raises(ValueError):
            study.summarize(bad)


@pytest.mark.parametrize("row,key,value", [
    (0, "static_force_error_N", 1e-7), (0, "peak_tilt_rad", 1e-7),
    (1, "clipped_steps", 1), (2, "tilt_rmse_rad", 0.),
    (3, "height_rmse_m", .00111), (4, "first_push_delta_rad", 1e-8),
    (5, "tilt_rmse_rad", .031), (5, "peak_tilt_rad", .061),
    (5, "relative_rmse_m", .028), (16, "height_rmse_m", .0031),
])
def test_one_failed_trial_is_not_averaged_away(rows, row, key, value):
    rows[row][key] = value
    assert not study.summarize(rows)["passed"]


def test_score_uses_full_endpoint_vector_and_exact_discrete_pulse():
    points = np.array([[0., .4, 0.], [0., -.4, 0.]])
    trace = study.dyn.simulate(.8, .35, "right", "height")
    trace["theta"][-1] = np.pi
    report = study.score(points, .35, "right", "height", trace)
    assert report["relative_rmse_m"] == pytest.approx(study.rms(1.6 * np.sin(trace["theta"] / 2)))
    assert report["peak_end_difference_m"] < .8
    assert report["static_force_error_N"] < 1e-9
    trace["down"][465, 1] = .3
    with pytest.raises(ValueError, match="disturbance"):
        study.score(points, .35, "right", "height", trace)
