"""Integer clock corrections and paired calibration residual summaries."""

import math
from numbers import Integral, Real
from statistics import mean


_PPB = 1_000_000_000
_MAX_NS = 2**63 - 1


def corrected_ns(stamp: int, anchor_ns: int, offset_ns: int, drift_ppb: int) -> int:
    """Correct an absolute nanosecond timestamp with ties to even on the drift term."""
    args = stamp, anchor_ns, offset_ns, drift_ppb
    if any(isinstance(x, bool) or not isinstance(x, Integral) for x in args):
        raise ValueError("invalid_clock")
    # Promote fixed-width integer inputs before subtracting epochs or multiplying.
    stamp, anchor_ns, offset_ns, drift_ppb = map(int, args)
    if not (0 <= stamp <= _MAX_NS and 0 <= anchor_ns <= _MAX_NS and drift_ppb > -_PPB):
        raise ValueError("invalid_clock")
    drift, remainder = divmod((stamp - anchor_ns) * drift_ppb, _PPB)
    # divmod rounds down even for negative products, with a nonnegative remainder.
    if remainder * 2 > _PPB or (remainder * 2 == _PPB and drift % 2):
        drift += 1
    result = stamp + offset_ns + drift
    if not 0 <= result <= _MAX_NS:
        raise ValueError("invalid_clock")
    return result


def _summary(values):
    if any(isinstance(x, bool) or not isinstance(x, Real) for x in values):
        raise ValueError("invalid_residuals")
    try:
        samples = [int(x) if isinstance(x, Integral) else float(x) for x in values]
        if not all(math.isfinite(x) for x in samples):
            raise ValueError("invalid_residuals")
        peak = float(max(map(abs, samples)))
        # Normalize before squaring to avoid overflow for finite large residuals.
        rms = math.sqrt(math.fsum((x / peak)**2 for x in samples) / len(samples)) * peak if peak else 0.0
        return {"bias": float(mean(samples)), "rmse": rms, "max_abs": peak}
    except OverflowError:
        raise ValueError("invalid_residuals") from None


def compare(before, after) -> dict:
    """Compare aligned, signed prediction-minus-reference residuals."""
    if (not isinstance(before, (list, tuple)) or not isinstance(after, (list, tuple))
            or not before or len(before) != len(after)):
        raise ValueError("invalid_residuals")
    old, new = _summary(before), _summary(after)
    return {"count": len(before), "before": old, "after": new,
            "worse": new["rmse"] > old["rmse"]}
