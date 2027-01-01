"""Reconstruct acceleration from one 500 Hz velocity record, without crossing gaps."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import savgol_coeffs


DT = 0.002
WINDOW = 25
METHODS = ("central", "savgol")
_NOISE = {"noise_001": 0.01, "noise_005": 0.05}
_DELAY = {"delay_1": 1, "delay_3": 3}
_DROP = {"drop_01": 0.01, "drop_05": 0.05}
CONDITIONS = ("clean", *_NOISE, *_DELAY, *_DROP)
_SG = [savgol_coeffs(WINDOW, 3, deriv=d, delta=DT, use="dot") for d in (0, 1)]


def _validate(obs):
    if not isinstance(obs, dict) or set(obs) != {"time", "q", "dq", "tau"}:
        raise ValueError("expected exactly time, q, dq, tau")
    time = obs["time"]
    if not isinstance(time, np.ndarray) or time.ndim != 1 or len(time) < WINDOW:
        raise ValueError("expected a time vector with at least 25 samples")
    for name, values in obs.items():
        shape = (len(time),) if name == "time" else (len(time), 7)
        if (not isinstance(values, np.ndarray) or values.dtype != np.float64
                or values.shape != shape or not np.isfinite(values).all()):
            raise ValueError(f"invalid {name} observations")
    if not np.allclose(np.diff(time), DT, rtol=0, atol=1e-12):
        raise ValueError("expected uniformly spaced 0.002 s samples")


def reconstruct(obs: dict, condition: str, method: str, rng: np.random.Generator) -> dict:
    """Use identical RNG seeds for paired comparisons of both methods."""
    _validate(obs)
    if condition not in CONDITIONS or method not in METHODS:
        raise ValueError("unknown observation condition or method")
    if not isinstance(rng, np.random.Generator):
        raise ValueError("expected a NumPy Generator")

    velocity = obs["dq"]
    valid = np.ones(len(velocity), dtype=bool)
    lag = _DELAY.get(condition, 0)
    valid[:lag] = False  # No delayed torque is available before this sample.
    if condition in _NOISE:
        velocity = velocity + rng.normal(0, _NOISE[condition], velocity.shape)
    elif condition in _DROP:
        valid = rng.random(len(valid)) >= _DROP[condition]

    starts = np.flatnonzero(sliding_window_view(valid, WINDOW).all(axis=1))
    if not len(starts):
        raise ValueError("no complete 25-sample window")
    mid = starts + WINDOW // 2
    if method == "central":
        dq = velocity[mid]
        ddq = (velocity[mid + 1] - velocity[mid - 1]) / (2 * DT)
    else:
        windows = sliding_window_view(velocity, WINDOW, axis=0)[starts]
        dq, ddq = (windows @ coefficients for coefficients in _SG)
    if not np.isfinite(dq).all() or not np.isfinite(ddq).all():
        raise ValueError("nonfinite reconstructed velocity or acceleration")
    return {"time": obs["time"][mid], "q": obs["q"][mid], "dq": dq,
            "ddq": ddq, "tau": obs["tau"][mid - lag]}
