import numpy as np
import pytest

from acceleration import estimate


def masks(n):
    return np.ones(n, dtype=bool), np.zeros(n, dtype=bool)


@pytest.mark.parametrize("irregular", [False, True])
def test_exact_cubic_on_actual_times_with_large_epoch(irregular):
    gaps = np.full(60, 2_000_000, dtype=np.int64)
    if irregular:
        gaps += np.random.default_rng(42).integers(-450_000, 450_000, len(gaps))
    relative = np.r_[0, np.cumsum(gaps)]
    time_ns = relative + 8_000_000_000_000_000_001
    t = relative[:, None] / 1e9
    axes = np.arange(1.0, 15.0)
    dq = axes * (0.3 + 2*t - 4*t**2 + 5*t**3)
    expected = axes * (2 - 8*t + 15*t**2)
    for values in (time_ns, dq):
        values.flags.writeable = False
    ddq, reasons = estimate(time_ns, dq, *masks(len(t)))
    assert ddq.dtype == np.float64 and ddq.shape == dq.shape
    assert reasons.tolist() == ["edge"] * 5 + ["valid"] * 51 + ["edge"] * 5
    np.testing.assert_allclose(ddq[5:-5], expected[5:-5], atol=1e-11, rtol=0)
    assert np.isnan(ddq[reasons != "valid"]).all()


def test_split_exclusion_and_missing_value_interrupt_windows():
    time_ns = np.arange(46, dtype=np.int64) * 1_000_000
    dq = np.zeros((46, 14))
    usable, split = masks(46)
    split[[0, 11]] = True
    usable[22] = False
    dq[34, 2] = np.nan
    for slope, start in enumerate([0, 11, 23, 35], 1):
        dq[start:start + 11] = 100 * slope + slope * np.arange(11)[:, None] * 0.001
    ddq, reasons = estimate(time_ns, dq, usable, split)
    centers = np.array([5, 16, 28, 40])
    np.testing.assert_array_equal(np.flatnonzero(reasons == "valid"), centers)
    np.testing.assert_array_equal(np.flatnonzero(reasons == "excluded"), [22, 34])
    np.testing.assert_allclose(ddq[centers], np.repeat(np.arange(1, 5)[:, None], 14, axis=1))
    assert np.isnan(ddq[reasons != "valid"]).all()


def test_short_runs_and_consecutive_exclusions():
    usable, split = masks(25)
    usable[10:12] = False
    split[[11, 12, 22, 23]] = True
    ddq, reasons = estimate(np.arange(25), np.zeros((25, 14)), usable, split)
    assert reasons.tolist() == ["short"] * 10 + ["excluded"] * 2 + ["short"] * 13
    assert np.isnan(ddq).all()


def test_ill_conditioned_center_does_not_invalidate_next_window():
    time_ns = np.r_[0, 10_000_000_000 + np.arange(11, dtype=np.int64)]
    dq = np.repeat(np.arange(12)[:, None], 14, axis=1)
    ddq, reasons = estimate(time_ns, dq, *masks(12))
    assert reasons[5] == "ill_conditioned" and np.isnan(ddq[5]).all()
    assert reasons[6] == "valid"
    np.testing.assert_allclose(ddq[6], 1e9, rtol=1e-12)


def test_reject_malformed_time_and_masks():
    t = np.arange(12, dtype=np.int64)
    dq = np.ones((12, 14))
    usable, split = masks(12)
    for bad in [t.astype(float), t[::-1], t * 0, t - 1]:
        with pytest.raises(ValueError, match="invalid_time_ns"):
            estimate(bad, dq, usable, split)
    with pytest.raises(ValueError, match="invalid_dq"):
        estimate(t, dq[:, :-1], usable, split)
    for bad in [split[:-1], split.astype(int)]:
        with pytest.raises(ValueError, match="invalid_mask"):
            estimate(t, dq, usable, bad)
