"""Identify a static payload mass and first moment in the right hand frame."""

import numpy as np
import pinocchio as pin


FIXED_COM = np.array([0.08, 0.0, 0.0])
MASS_FLOOR = 0.005  # kg
MAX_DISTANCE = 0.3  # m
ROUND_OFF = 1e-12


def _regression(urdf, q, tau):
    model = pin.buildModelFromXML(urdf.decode())
    hand = model.getFrameId("right_rubber_hand")
    if model.nq != 7 or model.nv != 7 or hand >= model.nframes:
        raise ValueError("expected the fixed-base G1 right arm and hand")
    data = model.createData()
    matrix = np.empty((len(q), 7, 4))
    residual = np.empty_like(tau, dtype=float)
    for i, pose in enumerate(q):
        residual[i] = tau[i] - pin.computeGeneralizedGravity(model, data, pose)
        pin.framesForwardKinematics(model, data, pose)
        force = -data.oMf[hand].rotation.T @ model.gravity.linear
        jac = pin.computeFrameJacobian(model, data, pose, hand, pin.LOCAL)
        # In hand coordinates the supporting wrench is (m f, h × f), h = m c.
        matrix[i, :, 0] = jac[:3].T @ force
        matrix[i, :, 1:] = -jac[3:].T @ pin.skew(force)
    return matrix.reshape(-1, 4), residual.ravel()


def _payload(mass, com):
    if not np.isfinite(mass) or mass < -MASS_FLOOR - ROUND_OFF:
        raise ValueError("invalid payload mass")
    if mass <= MASS_FLOOR + ROUND_OFF:
        return {"mass_kg": 0.0, "com_m": None}
    if not np.isfinite(com).all() or np.linalg.norm(com) > MAX_DISTANCE + ROUND_OFF:
        raise ValueError("invalid payload COM distance")
    return {"mass_kg": float(mass), "com_m": com.tolist()}


def fit(urdf: bytes, q: np.ndarray, tau: np.ndarray) -> dict:
    """Compare fixed and free COM fits on the same static torque measurements."""
    for values in (q, tau):
        if (not isinstance(values, np.ndarray) or values.ndim != 2 or values.shape[1] != 7
                or values.dtype.kind not in "iuf" or not np.isfinite(values).all()):
            raise ValueError("expected finite N x 7 observations")
    if q.shape != tau.shape or len(q) < 2 or np.all(q == q[0]):
        raise ValueError("expected paired observations at distinct postures")
    matrix, residual = _regression(urdf, q.astype(float, copy=False), tau)

    # Probe 10 g in mass and 0.001 kg·m in each first moment before normalization.
    norms = np.linalg.norm(matrix, axis=0)
    signal = norms * [0.01, 0.001, 0.001, 0.001] / np.sqrt(len(matrix))
    threshold = 1e-10
    if not np.isfinite(signal).all() or np.any(signal <= threshold):
        raise ValueError("insufficient excitation: weak or nonfinite column")
    scaled, _, rank, singular = np.linalg.lstsq(matrix / norms, residual, rcond=None)
    if rank != 4:
        raise ValueError(f"insufficient excitation: rank {rank} < 4")
    condition = float(singular[0] / singular[-1])
    if condition > 100:
        raise ValueError(f"insufficient excitation: condition {condition} > 100")

    column = matrix @ np.r_[1.0, FIXED_COM]
    fixed_mass = (column @ residual) / (column @ column)
    free = scaled / norms
    center = free[1:] / free[0] if free[0] > MASS_FLOOR else None
    return {
        "fixed": _payload(fixed_mass, FIXED_COM),
        "free": _payload(free[0], center),
        "diagnostics": {
            "rank": int(rank), "condition": condition, "singular_values": singular.tolist(),
            "signal_rms_Nm": signal.tolist(), "threshold_Nm": threshold,
        },
    }
