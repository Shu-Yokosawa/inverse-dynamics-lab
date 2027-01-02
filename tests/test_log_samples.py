import numpy as np
import pytest

from log_samples import parse


NAMES = [f"{arm}_{i}" for arm in ("left", "right") for i in range(7)]
SIGNALS = ["q", "dq", "joint_torque", "motor_current", "torque_command"]


def make_csv(times, signals=("q",), arrivals=None, names=NAMES):
    header = ["time"] if arrivals is None else ["time", "received"]
    header.extend(f"{s}:{name}" for s in signals for name in names)
    lines = [",".join(header)]
    for i, t in enumerate(times):
        row = [str(t)] if arrivals is None else [str(t), str(arrivals[i])]
        row.extend(str(x) for x in range(14 * len(signals)))
        lines.append(",".join(row))
    return ("\r\n".join(lines) + "\r\n").encode()


@pytest.mark.parametrize("unit,start,end", [
    ("s", "1700000000.000000001", "1700000000.0000000020"),
    ("ms", "1700000000000.000001", "1700000000000.0000020"),
    ("us", "1700000000000000.001", "1700000000000000.0020"),
    ("ns", "1700000000000000001", "1.700000000000000002e18"),
])
def test_epoch_with_one_ns_separation(unit, start, end):
    raw = make_csv([start, end], arrivals=[end, end])
    out = parse(raw, NAMES, ["q"], unit, 1, True)
    ns = 1_700_000_000_000_000_001
    np.testing.assert_array_equal(out["time_ns"], [ns, ns + 1])
    np.testing.assert_array_equal(out["received_ns"], [ns + 1, ns + 1])
    np.testing.assert_array_equal(out["time"], [0.0, 1e-9])
    assert out["time_ns"].dtype == out["received_ns"].dtype == out["segment"].dtype == np.int64
    assert out["time"].dtype == np.float64 and out["jitter"].dtype == np.bool_


def test_exact_jitter_and_gap_thresholds_do_not_overflow():
    times = [0, 90, 200, 311, 400, 550, 701, 2**63 - 1]
    out = parse(make_csv(times), NAMES, ["q"], "ns", 100, False)
    np.testing.assert_array_equal(out["jitter"], [False, False, False, True, True, True, True, True])
    np.testing.assert_array_equal(out["segment"], [0, 0, 0, 0, 0, 0, 1, 2])
    assert "received_ns" not in out


def test_optional_blanks_keep_nan_in_the_right_signal_and_axis():
    raw = make_csv([0, 1], SIGNALS)
    for index in (14, 29, 44, 59):
        raw = raw.replace(f",{index},".encode(), b",,", 1)
    out = parse(raw, NAMES, SIGNALS, "ms", 1_000_000, False)
    for i, signal in enumerate(SIGNALS):
        expected = np.tile(np.arange(14, dtype=float) + 14 * i, (2, 1))
        if i:
            expected[0, i - 1] = np.nan
        np.testing.assert_array_equal(out[signal], expected)
        assert out[signal].dtype == np.float64


@pytest.mark.parametrize("raw,code", [
    (b"\xff", "invalid_utf8"),
    (b'"private', "invalid_csv"),
    (make_csv([1, 2], names=NAMES[7:] + NAMES[:7]), "header_mismatch"),
    (make_csv([1, 2], arrivals=[1, 2]), "header_mismatch"),
    (make_csv([1, 2]).replace(b",3,", b","), "column_count"),
    (make_csv([1]), "too_few_rows"),
    (make_csv(["private", 2]), "invalid_time"),
    (make_csv([-1, 2]), "negative_time"),
    (make_csv(["1.000000000000000000000000000000001", 2]), "subnanosecond_time"),
    (make_csv([1, 2**63]), "time_overflow"),
    (make_csv([1, 1]), "duplicate_time"),
    (make_csv([2, 1]), "reversed_time"),
    (make_csv([1, 2]).replace(b",3,", b",,"), "missing_q"),
    (make_csv([1, 2]).replace(b",3,", b",private,"), "invalid_number"),
])
def test_invalid_inputs_reveal_only_fixed_codes(raw, code):
    with pytest.raises(ValueError) as exc:
        parse(raw, NAMES, ["q"], "ns", 1, False)
    assert exc.value.args == (code,)


@pytest.mark.parametrize("signal", SIGNALS)
@pytest.mark.parametrize("bad", ["nan", "-inf", "1e999", "private", " "])
def test_nonfinite_or_invalid_numeric_field(signal, bad):
    field = SIGNALS.index(signal) * 14 + 1
    raw = make_csv([0, 1], SIGNALS).replace(f",{field},".encode(), f",{bad},".encode())
    with pytest.raises(ValueError, match="^invalid_number$"):
        parse(raw, NAMES, SIGNALS, "ns", 1, False)


def test_arrival_schema_and_signal_order():
    raw = make_csv([1, 2], arrivals=[1, 1])
    with pytest.raises(ValueError, match="^received_before_time$"):
        parse(raw, NAMES, ["q"], "ns", 1, True)
    with pytest.raises(ValueError, match="^header_mismatch$"):
        parse(make_csv([1, 2], SIGNALS[::-1]), NAMES, SIGNALS, "ns", 1, False)
    for names, signals in [(NAMES[:-1], ["q"]), (NAMES[:7] * 2, ["q"]), (NAMES, ["dq"]),
                           (NAMES, ["q", "q"]), (NAMES, ["q", "tau"])]:
        with pytest.raises(ValueError, match="^invalid_schema$"):
            parse(raw, names, signals, "ns", 1, True)
    with pytest.raises(ValueError, match="^invalid_time_unit$"):
        parse(raw, NAMES, ["q"], "minutes", 1, True)
    with pytest.raises(ValueError, match="^invalid_period$"):
        parse(raw, NAMES, ["q"], "ns", 0, True)
