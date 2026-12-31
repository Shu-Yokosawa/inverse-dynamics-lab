import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pinocchio as pin

import g1_model


def _offset(node):
    origin = node.find("origin")
    # The palm mount and both inertial frames are aligned with the wrist.
    assert origin.get("rpy") == "0 0 0"
    return np.fromstring(origin.get("xyz"), sep=" ")


def _wrist_inertia(root):
    mount = root.find("joint[@name='right_hand_palm_joint']")
    assert mount.get("type") == "fixed"
    parts = []
    for name, offset in [("right_wrist_yaw_link", np.zeros(3)), ("right_rubber_hand", _offset(mount))]:
        body = root.find(f"link[@name='{name}']/inertial")
        mass = float(body.find("mass").get("value"))
        tensor = body.find("inertia").attrib
        xx, xy, xz, yy, yz, zz = (float(tensor[k]) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"))
        inertia = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        parts.append((mass, offset + _offset(body), inertia))

    total = sum(m for m, _, _ in parts)
    com = sum(m * c for m, c, _ in parts) / total
    combined = np.zeros((3, 3))
    for mass, center, inertia in parts:
        d = center - com
        combined += inertia + mass * ((d @ d) * np.eye(3) - np.outer(d, d))
    return total, com, combined


def test_fixed_hand_inertia_about_combined_center_of_mass():
    urdf = g1_model.prepare().decode()
    expected = _wrist_inertia(ET.fromstring(urdf))
    mj = mujoco.MjModel.from_xml_string(urdf)
    wrist = mj.body("right_wrist_yaw_link")
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, wrist.iquat)
    rotation = rotation.reshape(3, 3)
    tensor = rotation @ np.diag(wrist.inertia) @ rotation.T

    model = pin.buildModelFromXML(urdf)
    tip = model.inertias[model.getJointId("right_wrist_yaw_joint")]
    for actual in [(wrist.mass[0], wrist.ipos, tensor), (tip.mass, tip.lever, tip.inertia)]:
        for value, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(value, reference, rtol=0, atol=1e-14)
