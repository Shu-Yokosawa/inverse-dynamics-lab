from itertools import product

import numpy as np
import pytest

import support_study as study


POINTS = np.array([[0., .5, 0.], [0., -.5, 0.]])
EFFORT = np.full(14, 10.)


@pytest.fixture
def matrix():
    # An analytic 1 m fixture with a unit joint moment arm on each side.
    rows = []
    for f, s, mode in product((.25, .5, .75), (0., 2., 4.), ("equal", "balanced")):
        r = .5 if mode == "equal" else f
        rows.append(dict(fraction=f, squeeze_N=s, mode=mode,
                         hands_N=[[0., -s, 3.924*(1-r)], [0., s, 3.924*r]],
                         net_N=[0.]*3, moment_Nm=[3.924*(f-r), 0., 0.],
                         tau_Nm=[s]*14, mj_tau_Nm=[s]*14,
                         swapped_moment_Nm=abs(3.924*(1-r-f)), sign_error_Nm=2.))
    return rows


def test_analytic_gate(matrix):
    result = study.summarize(matrix, POINTS, EFFORT)
    assert result["passed"]
    assert result["min_offcenter_equal_Nm"] == pytest.approx(.981)
    assert result["min_offcenter_swapped_Nm"] == pytest.approx(1.962)
    assert result["min_arm_change_Nm"] == 4
    assert not study.summarize(matrix, POINTS, EFFORT / 3)["passed"]


@pytest.mark.parametrize("key", ["net_N", "moment_Nm", "hands_N", "mj_tau_Nm", "sign_error_Nm",
                                 "swapped_moment_Nm", "frozen_right"])
def test_reject_broken_trial(matrix, key):
    row = matrix[5]  # 25%, 4 N, balanced
    if key == "frozen_right":
        for k in ("tau_Nm", "mj_tau_Nm"):
            row[k][7:] = [0.]*7
    elif key == "hands_N":
        row[key][0][1] *= -1
    elif key in ("sign_error_Nm", "swapped_moment_Nm"):
        row[key] = 0.
    else:
        row[key][0] += .01
    assert not study.summarize(matrix, POINTS, EFFORT)["passed"]


def test_malformed_matrix(matrix):
    with pytest.raises(ValueError):
        study.summarize(matrix + matrix[:1], POINTS, EFFORT)
    with pytest.raises(ValueError):
        study.summarize(matrix[:-1], POINTS, EFFORT)
    matrix[0]["net_N"][1] = np.nan
    with pytest.raises(ValueError):
        study.summarize(matrix, POINTS, EFFORT)
