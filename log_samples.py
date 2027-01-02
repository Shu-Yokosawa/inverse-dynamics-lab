"""Strict, value-redacting parser for a single 14-axis observation CSV."""

import csv
import io
import math
import re
from decimal import Decimal, InvalidOperation

import numpy as np


_SIGNALS = {"q", "dq", "joint_torque", "motor_current", "torque_command"}
_SCALE = {"s": 9, "ms": 6, "us": 3, "ns": 0}
_MAX_NS = int(np.iinfo(np.int64).max)
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _timestamp(text, scale):
    if not _NUMBER.fullmatch(text):
        raise ValueError("invalid_time")
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise ValueError("invalid_time") from None
    if value < 0:
        raise ValueError("negative_time")
    if value.is_zero():
        return 0
    # Shift the decimal point without a float conversion or Decimal context rounding.
    _, digits, exponent = value.as_tuple()
    places = len(digits) + exponent + scale
    if places > 19:
        raise ValueError("time_overflow")
    if places < 1 or any(digits[places:]):
        raise ValueError("subnanosecond_time")
    ns = int("".join(map(str, digits[:places]))) * 10 ** max(0, places - len(digits))
    if ns > _MAX_NS:
        raise ValueError("time_overflow")
    return ns


def _sample(text, required):
    if text == "":
        if required:
            raise ValueError("missing_q")
        return math.nan
    if not _NUMBER.fullmatch(text):
        raise ValueError("invalid_number")
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("invalid_number")
    return value


def parse(raw: bytes, names: list[str], signals: list[str], unit: str,
          period_ns: int, received: bool) -> dict[str, np.ndarray]:
    """Keep absolute ns and subtract the first timestamp before converting to seconds."""
    if (not isinstance(names, list) or len(names) != 14
            or not all(isinstance(x, str) and x for x in names) or len(set(names)) != 14
            or not isinstance(signals, list) or not all(isinstance(x, str) for x in signals)
            or "q" not in signals or len(signals) != len(set(signals))
            or not set(signals) <= _SIGNALS or type(received) is not bool):
        raise ValueError("invalid_schema")
    if not isinstance(unit, str) or unit not in _SCALE:
        raise ValueError("invalid_time_unit")
    if type(period_ns) is not int or not 0 < period_ns <= _MAX_NS:
        raise ValueError("invalid_period")
    if not isinstance(raw, bytes):
        raise ValueError("invalid_utf8")

    header = ["time", "received"] if received else ["time"]
    first = len(header)
    header.extend(f"{signal}:{name}" for signal in signals for name in names)
    times, arrivals, samples = [], [], []
    segments, jitter = [0], [False]
    try:
        rows = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        if next(rows, None) != header:
            raise ValueError("header_mismatch")
        for row in rows:
            if len(row) != len(header):
                raise ValueError("column_count")
            now = _timestamp(row[0], _SCALE[unit])
            if times:
                delta = now - times[-1]
                if delta <= 0:
                    raise ValueError("duplicate_time" if delta == 0 else "reversed_time")
                # Python integers avoid overflow even for very long dropouts.
                segments.append(segments[-1] + (2 * delta > 3 * period_ns))
                jitter.append(10 * abs(delta - period_ns) > period_ns)
            if received:
                arrival = _timestamp(row[1], _SCALE[unit])
                if arrival < now:
                    raise ValueError("received_before_time")
                arrivals.append(arrival)
            times.append(now)
            samples.append([_sample(cell, signals[i // 14] == "q")
                            for i, cell in enumerate(row[first:])])
    except UnicodeDecodeError:
        raise ValueError("invalid_utf8") from None
    except csv.Error:
        raise ValueError("invalid_csv") from None
    if len(times) < 2:
        raise ValueError("too_few_rows")
    ns = np.asarray(times, dtype=np.int64)
    result = {"time_ns": ns, "time": (ns - ns[0]) / 1e9,
              "segment": np.asarray(segments, dtype=np.int64), "jitter": np.asarray(jitter)}
    if received:
        result["received_ns"] = np.asarray(arrivals, dtype=np.int64)
    values = np.asarray(samples, dtype=np.float64)
    for i, signal in enumerate(signals):
        result[signal] = values[:, 14 * i:14 * (i + 1)]
    return result
