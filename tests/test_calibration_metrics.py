import json
from fractions import Fraction

import numpy as np
import pytest

from calibration_metrics import compare, corrected_ns


MAX_NS = 2**63 - 1


@pytest.mark.parametrize("difference,rounded", [
    (-5, -2), (-3, -2), (-1, 0), (1, 0), (3, 2), (5, 2),
])
def test_round_drift_not_absolute_epoch(difference, rounded):
    anchor = 8_000_000_000_000_000_001
    stamp = anchor + difference
    assert corrected_ns(stamp, anchor, -3, 500_000_000) == stamp - 3 + rounded
    assert corrected_ns(stamp, anchor, 7, -500_000_000) == stamp + 7 - rounded


@pytest.mark.parametrize("drift", [-999_999_999, -3_333_331, 1, 333_333])
def test_exact_large_product_and_signed_offset(drift):
    stamp = 7_000_000_000_000_000_001
    anchor = 101
    expected = stamp - 11 + round(Fraction((stamp - anchor) * drift, 1_000_000_000))
    actual = corrected_ns(np.int64(stamp), np.int64(anchor), -11, np.int64(drift))
    assert type(actual) is int and actual == expected


def test_int64_boundaries_and_sub_half_rounding():
    assert corrected_ns(0, 0, 0, 0) == 0
    assert corrected_ns(MAX_NS, MAX_NS, 0, 0) == MAX_NS
    assert corrected_ns(101, 100, 0, 499_999_999) == 101
    assert corrected_ns(101, 100, 0, 500_000_001) == 102
    assert corrected_ns(101, 100, 0, -500_000_001) == 100


@pytest.mark.parametrize("args", [
    (-1, 0, 1, 0), (MAX_NS + 1, 0, -1, 0), (0, -1, 0, 0), (0, MAX_NS + 1, 0, 0),
    (0, 0, -1, 0), (MAX_NS, 0, 0, 1), (1, 1, 0, -1_000_000_000),
    (1, 1, 0, -1_000_000_001), (True, 1, 0, 0), (1, 1, 0.0, 0), (1, 1, 0, 1.5),
])
def test_invalid_clock_or_out_of_range_result(args):
    with pytest.raises(ValueError, match="^invalid_clock$"):
        corrected_ns(*args)


def test_signed_bias_and_worsening_follow_rmse_only():
    result = compare([1, 1], [-3.0, 3])
    assert result == {"count": 2, "before": {"bias": 1.0, "rmse": 1.0, "max_abs": 1.0},
                      "after": {"bias": 0.0, "rmse": 3.0, "max_abs": 3.0}, "worse": True}
    assert compare([3, -4.0], [-3.0, 4])["worse"] is False
    improved = compare([-3.0, 4, -5], [0, 0, 0])
    assert improved["before"]["bias"] == pytest.approx(-4 / 3)
    assert improved["before"]["rmse"] == pytest.approx((50 / 3)**0.5)
    assert improved["after"]["rmse"] == 0 and not improved["worse"]


def test_large_residuals_stay_finite_and_signed():
    result = compare([1e308, 1e308], [MAX_NS, 1 - MAX_NS])
    json.dumps(result, allow_nan=False)
    assert result["after"]["bias"] == 0.5
    assert result["before"]["rmse"] == result["before"]["bias"] == 1e308


@pytest.mark.parametrize("bad", [[], [1, 2], [np.inf], [np.nan], [True], ["1"], [10**400], [[1]]])
def test_reject_empty_mismatched_or_nonnumeric_pairs(bad):
    for pair in [(bad, [1]), ([1], bad), ([], [])]:
        with pytest.raises(ValueError, match="^invalid_residuals$"):
            compare(*pair)
