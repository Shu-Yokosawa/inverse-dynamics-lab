"""Centered local cubic derivatives for segmented 14-axis velocity records."""

import numpy as np


WINDOW = 11
HALF = WINDOW // 2
MAX_CONDITION = 1e6


def _weights(offsets_ns):
    scale_ns = max(-offsets_ns[0], offsets_ns[-1])
    x = offsets_ns / scale_ns
    design = np.vander(x, 4, increasing=True)
    # Minimum-norm solution of A.T @ w = e1 extracts the linear coefficient
    # of the least-squares cubic. The center is x=0, so this is its derivative.
    weights, _, rank, singular = np.linalg.lstsq(design.T, [0., 1., 0., 0.], rcond=None)
    if rank < 4 or singular[0] > MAX_CONDITION * singular[-1]:
        return None
    return weights * (1e9 / scale_ns)


def _segments(usable, split):
    """Yield half-open usable ranges, cutting immediately before each marked row."""
    start = 0
    for i in range(len(usable)):
        if not usable[i] or split[i]:
            if start < i:
                yield start, i
            start = i if usable[i] else i + 1
    if start < len(usable):
        yield start, len(usable)


def estimate(time_ns, dq, usable, split):
    """Return acceleration in rad/s² and a reason code for every original row."""
    if (not isinstance(time_ns, np.ndarray) or time_ns.ndim != 1 or time_ns.dtype != np.int64
            or np.any(time_ns < 0) or np.any(time_ns[1:] <= time_ns[:-1])):
        raise ValueError("invalid_time_ns")
    n = len(time_ns)
    if not isinstance(dq, np.ndarray) or dq.shape != (n, 14) or dq.dtype.kind not in "iuf":
        raise ValueError("invalid_dq")
    for mask in (usable, split):
        if not isinstance(mask, np.ndarray) or mask.shape != (n,) or mask.dtype != np.bool_:
            raise ValueError("invalid_mask")

    ddq = np.full((n, 14), np.nan)
    reasons = np.full(n, "excluded", dtype="U15")
    last_grid = None
    for start, end in _segments(usable & np.isfinite(dq).all(axis=1), split):
        if end - start < WINDOW:
            reasons[start:end] = "short"
            continue
        reasons[start:end] = "edge"
        for i in range(start + HALF, end - HALF):
            rows = slice(i - HALF, i + HALF + 1)
            # Subtract the epoch as integers. Retain only one grid for uniform runs.
            offsets = time_ns[rows] - time_ns[i]
            grid = offsets.tobytes()
            if grid != last_grid:
                weights = _weights(offsets)
                last_grid = grid
            if weights is None:
                reasons[i] = "ill_conditioned"
                continue
            centered = np.subtract(dq[rows], dq[i], dtype=np.float64)
            ddq[i] = weights @ centered
            if not np.isfinite(ddq[i]).all():
                raise ValueError("nonfinite_derivative")
            reasons[i] = "valid"
    return ddq, reasons
