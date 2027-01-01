"""G1 payload geometry and excitation diagnostics independent of plant truth."""

import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin


RADIUS_M = 0.04
ELBOW = 3


def with_payload(urdf: bytes, mass_kg: float) -> bytes:
    """Attach a solid sphere 8 cm along the hand frame's x axis."""
    if not np.isfinite(mass_kg) or mass_kg < 0:
        raise ValueError("invalid payload mass")
    if mass_kg == 0:
        return urdf
    root = ET.fromstring(urdf)
    link = ET.SubElement(root, "link", name="payload")
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=str(mass_kg))
    moment = str(0.4 * mass_kg * RADIUS_M**2)
    ET.SubElement(inertial, "inertia", ixx=moment, iyy=moment, izz=moment, ixy="0", ixz="0", iyz="0")
    joint = ET.SubElement(root, "joint", name="payload_mount", type="fixed")
    ET.SubElement(joint, "parent", link="right_rubber_hand")
    ET.SubElement(joint, "child", link="payload")
    ET.SubElement(joint, "origin", xyz="0.08 0 0", rpy="0 0 0")
    return ET.tostring(root)


def regression(urdf: bytes, obs: dict) -> tuple[np.ndarray, np.ndarray]:
    """Stack sample-major torque rows. Columns are kg and N m s/rad sensitivities."""
    nominal = pin.buildModelFromXML(urdf.decode())
    unit = pin.buildModelFromXML(with_payload(urdf, 1.0).decode())
    if nominal.names[ELBOW + 1] != "right_elbow_joint":
        raise ValueError("expected elbow at coordinate 3")
    data, unit_data = nominal.createData(), unit.createData()
    shape = (len(obs["time"]), 7)
    if any(obs[k].shape != shape for k in ("q", "dq", "ddq", "tau")):
        raise ValueError("invalid observation shape")
    base = np.empty(shape)
    columns = np.zeros((*shape, 2))
    for i, state in enumerate(zip(obs["q"], obs["dq"], obs["ddq"], strict=True)):
        base[i] = pin.rnea(nominal, data, *state)
        columns[i, :, 0] = pin.rnea(unit, unit_data, *state) - base[i]
    columns[:, ELBOW, 1] = obs["dq"][:, ELBOW]
    return columns.reshape(-1, 2), (obs["tau"] - base).ravel()


def sensitivity(matrix: np.ndarray, floor_nm: float) -> dict:
    """Reject unobservable columns before scaling so tiny velocities stay tiny."""
    if matrix.ndim != 2 or matrix.shape[1] != 2 or len(matrix) < 2:
        raise ValueError("expected a two-column regression matrix")
    if not np.isfinite(matrix).all() or not np.isfinite(floor_nm) or floor_nm < 0:
        raise ValueError("invalid sensitivity inputs")
    norms = np.linalg.norm(matrix, axis=0)
    signal = 0.01 * norms / np.sqrt(len(matrix))
    threshold = 100 * max(floor_nm, 1e-12)
    weak = [label for label, rms in zip(("mass", "viscosity"), signal) if rms <= threshold]
    result = {"signal_rms_Nm": signal.tolist(), "threshold_Nm": threshold,
              "weak": weak, "identifiable": False}
    if weak:
        return result
    singular = np.linalg.svd(matrix / norms, compute_uv=False)
    rank = int(np.sum(singular > singular[0] * max(matrix.shape) * np.finfo(float).eps))
    condition = float(singular[0] / singular[1]) if rank == 2 else None
    result.update(singular_values=singular.tolist(), rank=rank, condition=condition,
                  identifiable=rank == 2 and condition <= 100)
    return result
