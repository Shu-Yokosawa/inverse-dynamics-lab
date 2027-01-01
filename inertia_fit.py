"""Identify payload inertia about its COM, expressed in right-hand axes."""

import numpy as np
import pinocchio as pin


# Symmetric basis in URDF order: xx, yy, zz, xy, xz, yz.
_BASIS = np.zeros((6, 3, 3))
for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
    _BASIS[k, i, j] = _BASIS[k, j, i] = 1.0


def _point_mass_model(urdf, payload):
    if not isinstance(payload, dict) or set(payload) != {"mass_kg", "com_m"}:
        raise ValueError("expected payload mass and COM")
    mass, center = payload["mass_kg"], payload["com_m"]
    if (type(mass) not in (int, float) or not np.isfinite(mass) or mass <= 0.005 + 1e-12
            or not isinstance(center, list) or len(center) != 3
            or any(type(x) not in (int, float) or not np.isfinite(x) for x in center)
            or np.linalg.norm(center) > 0.3 + 1e-12):
        raise ValueError("invalid or unresolved payload")

    model = pin.buildModelFromXML(urdf.decode())
    hand = model.getFrameId("right_rubber_hand")
    if model.nq != 7 or model.nv != 7 or hand >= model.nframes:
        raise ValueError("expected the fixed-base G1 right arm and hand")
    # Include translation and parallel-axis terms exactly once in the baseline.
    frame = model.frames[hand]
    point = pin.Inertia(mass, np.asarray(center, dtype=float), np.zeros((3, 3)))
    model.appendBodyToJoint(frame.parentJoint, point, frame.placement)
    return model, hand


def _regression(model, hand, obs):
    if not isinstance(obs, dict) or set(obs) != {"time", "q", "dq", "ddq", "tau"}:
        raise ValueError("expected time, q, dq, ddq, tau only")
    time = obs["time"]
    if not isinstance(time, np.ndarray) or time.ndim != 1 or time.size < 2:
        raise ValueError("expected a time vector with at least two samples")
    for name, values in obs.items():
        shape = (len(time),) if name == "time" else (len(time), 7)
        if (not isinstance(values, np.ndarray) or values.shape != shape
                or values.dtype != np.float64 or not np.isfinite(values).all()):
            raise ValueError(f"invalid {name} observations")
    if not np.allclose(np.diff(time), 0.002, rtol=0, atol=1e-12):
        raise ValueError("expected uniformly spaced 2 ms observations")

    data = model.createData()
    matrix = np.empty((len(time), 7, 6))
    residual = np.empty_like(obs["tau"])
    for t, (q, dq, ddq) in enumerate(zip(obs["q"], obs["dq"], obs["ddq"], strict=True)):
        residual[t] = obs["tau"][t] - pin.rnea(model, data, q, dq, ddq)
        pin.forwardKinematics(model, data, q, dq, ddq)
        omega = pin.getFrameVelocity(model, data, hand, pin.LOCAL).angular.copy()
        alpha = pin.getFrameAcceleration(model, data, hand, pin.LOCAL).angular.copy()
        jac = pin.computeFrameJacobian(model, data, q, hand, pin.LOCAL)[3:]
        # Each column maps one unit tensor to I α + ω × (I ω).
        moments = (_BASIS @ alpha).T + pin.skew(omega) @ (_BASIS @ omega).T
        matrix[t] = jac.T @ moments
    return matrix.reshape(-1, 6), residual.ravel()


def _correct(raw):
    second = 0.5 * np.trace(raw) * np.eye(3) - raw
    values, axes = np.linalg.eigh(second)
    if values[0] >= 1e-9:
        return raw, False
    second = (axes * np.maximum(values, 1e-9)) @ axes.T
    second = 0.5 * (second + second.T)
    return np.trace(second) * np.eye(3) - second, True


def fit(urdf: bytes, payload: dict, trials: list[dict]) -> dict:
    if not trials:
        raise ValueError("no training observations")
    model, hand = _point_mass_model(urdf, payload)
    blocks, targets = zip(*(_regression(model, hand, obs) for obs in trials))
    matrix, target = np.vstack(blocks), np.concatenate(targets)
    norms = np.linalg.norm(matrix, axis=0)
    signal = 1e-5 * norms / np.sqrt(len(matrix))
    threshold = 1e-10
    if not np.isfinite(target).all() or not np.isfinite(signal).all() or np.any(signal <= threshold):
        raise ValueError("insufficient excitation: weak column or nonfinite regression")
    scaled, _, rank, singular = np.linalg.lstsq(matrix / norms, target, rcond=None)
    if rank != 6:
        raise ValueError(f"insufficient excitation: rank {rank} < 6")
    condition = float(singular[0] / singular[-1])
    if condition > 100:
        raise ValueError(f"insufficient excitation: condition {condition} > 100")
    raw = np.einsum("k,kij->ij", scaled / norms, _BASIS)
    if not np.isfinite(raw).all():
        raise ValueError("nonfinite inertia estimate")
    tensor, corrected = _correct(raw)
    return {
        "raw": raw.tolist(), "tensor": tensor.tolist(), "corrected": corrected,
        "correction_norm": float(np.linalg.norm(tensor - raw)),
        "diagnostics": {
            "rank": int(rank), "condition": condition, "singular_values": singular.tolist(),
            "signal_rms_Nm": signal.tolist(), "threshold_Nm": threshold,
        },
    }
