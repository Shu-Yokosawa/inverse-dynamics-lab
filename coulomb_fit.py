"""Fit nested elbow friction models on identical seven-axis torque samples."""

import numpy as np
from scipy.optimize import nnls

import excitation


SPEED = 0.05  # rad/s
FIELDS = ("mass_kg", "viscosity_Nms", "coulomb_Nm")


def _validate(obs):
    if not isinstance(obs, dict) or set(obs) != {"time", "q", "dq", "ddq", "tau"}:
        raise ValueError("expected time, q, dq, ddq, tau only")
    time = obs["time"]
    if not isinstance(time, np.ndarray) or time.ndim != 1 or time.size == 0:
        raise ValueError("expected nonempty time vector")
    for name, values in obs.items():
        shape = (len(time),) if name == "time" else (len(time), 7)
        if (not isinstance(values, np.ndarray) or values.shape != shape
                or values.dtype != np.float64 or not np.isfinite(values).all()):
            raise ValueError(f"invalid {name} samples")
    if not np.allclose(np.diff(time), 0.002, rtol=0, atol=1e-12):
        raise ValueError("expected uniformly spaced 2 ms observations")


def _diagnostics(matrix, speed):
    positive = int(np.count_nonzero(speed > SPEED))
    negative = int(np.count_nonzero(speed < -SPEED))
    if not positive or not negative:
        raise ValueError("insufficient excitation: need elbow speeds above +0.05 and below -0.05")

    # Test the RMS torque response to a 0.01 SI perturbation before rescaling.
    norms = np.linalg.norm(matrix, axis=0)
    signal = 0.01 * norms / np.sqrt(len(matrix))
    threshold = 1e-10
    if not np.isfinite(signal).all() or np.any(signal <= threshold):
        raise ValueError("insufficient excitation: weak or nonfinite sensitivity")
    normalized = matrix / norms
    singular = np.linalg.svd(normalized, compute_uv=False)
    rank = int(np.sum(singular > singular[0] * max(matrix.shape) * np.finfo(float).eps))
    if rank != 3:
        raise ValueError(f"insufficient excitation: normalized rank {rank} < 3")
    condition = float(singular[0] / singular[-1])
    if condition > 100:
        raise ValueError(f"insufficient excitation: condition {condition} > 100")
    return {
        "rank": rank, "condition": condition,
        "positive_count": positive, "negative_count": negative,
        "low_speed_count": len(speed) - positive - negative,
        "friction_cosine": float(normalized[:, 1] @ normalized[:, 2]),
        "signal_rms_Nm": signal.tolist(), "threshold_Nm": threshold,
        "singular_values": singular.tolist(),
    }


def _fit(matrix, residual):
    params, _ = nnls(matrix, residual)
    if not np.isfinite(params).all():
        raise ValueError("nonfinite NNLS solution")
    params[params <= 1e-12] = 0.0
    values = params.tolist()
    if len(values) == 2:
        values.append(0.0)
    return dict(zip(FIELDS, values, strict=True))


def fit_case(urdf: bytes, trials: list[dict]) -> dict:
    if not trials:
        raise ValueError("no training observations")
    for obs in trials:
        _validate(obs)
    blocks, targets = zip(*(excitation.regression(urdf, obs) for obs in trials))
    residual = np.concatenate(targets)
    if not np.isfinite(residual).all():
        raise ValueError("nonfinite torque residual")
    speed = np.concatenate([obs["dq"][:, excitation.ELBOW] for obs in trials])
    coulomb = np.zeros_like(residual)
    coulomb[excitation.ELBOW::7] = np.tanh(speed / SPEED)
    matrix = np.column_stack((np.vstack(blocks), coulomb))
    diagnostics = _diagnostics(matrix, speed)
    return {"two": _fit(matrix[:, :2], residual), "three": _fit(matrix, residual),
            "diagnostics": diagnostics}
