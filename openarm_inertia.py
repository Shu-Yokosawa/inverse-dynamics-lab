"""URDF inertia checks and fixed-subtree composition, independent of simulation engines."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def _one(node, tag, *, optional=False):
    matches = node.findall(tag)
    if optional and not matches:
        return None
    if len(matches) != 1:
        raise ValueError(f"expected one {tag} in {node.tag}")
    return matches[0]


def _numbers(fields, count):
    values = np.array(fields, dtype=float)
    if values.shape != (count,) or not np.isfinite(values).all():
        raise ValueError(f"expected {count} finite values")
    return values


def _origin(node):
    origin = _one(node, "origin", optional=True)
    if origin is None:
        return np.zeros(3), np.eye(3)
    xyz = _numbers(origin.get("xyz", "0 0 0").split(), 3)
    rpy = _numbers(origin.get("rpy", "0 0 0").split(), 3)
    # URDF fixed-axis roll, pitch, yaw: Rz(yaw) Ry(pitch) Rx(roll).
    return xyz, Rotation.from_euler("xyz", rpy).as_matrix()


def _parse(urdf):
    try:
        root = ET.fromstring(urdf)
    except ET.ParseError as exc:
        raise ValueError("malformed URDF") from exc
    if root.tag != "robot" or not root.findall("link"):
        raise ValueError("expected URDF robot with links")
    children, bodies = {}, {}
    for link in root.findall("link"):
        name = link.get("name")
        if not name or name in children:
            raise ValueError("missing or duplicate link name")
        children[name] = []
        inertial = _one(link, "inertial", optional=True)
        if inertial is None:
            continue
        mass = float(_one(inertial, "mass").get("value", "nan"))
        if not np.isfinite(mass):
            raise ValueError(f"invalid mass for {name}")
        tensor = _one(inertial, "inertia")
        keys = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
        xx, xy, xz, yy, yz, zz = _numbers([tensor.get(k, "nan") for k in keys], 6)
        inertia = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        xyz, rotation = _origin(inertial)
        bodies[name] = mass, xyz, rotation, inertia

    joints, parents = set(), {}
    for joint in root.findall("joint"):
        name, kind = joint.get("name"), joint.get("type")
        if not name or name in joints or kind not in {
                "fixed", "revolute", "continuous", "prismatic", "floating", "planar"}:
            raise ValueError("invalid joint name or type")
        joints.add(name)
        parent = _one(joint, "parent").get("link")
        child = _one(joint, "child").get("link")
        if parent not in children or child not in children or child in parents:
            raise ValueError(f"invalid link references at joint {name}")
        parents[child] = parent
        while parent in parents:
            if parent == child:
                raise ValueError("cycle in joint graph")
            parent = parents[parent]
        xyz, rotation = _origin(joint)
        if kind == "fixed":
            children[parents[child]].append((child, xyz, rotation))
    return bodies, children


def inspect_links(urdf: bytes) -> dict:
    """Report each declared inertia's ascending principal values and triangle violation."""
    bodies, _ = _parse(urdf)
    result = {}
    for name, (mass, _, _, inertia) in bodies.items():
        moments = np.linalg.eigvalsh(inertia)
        excess = max(0.0, float(moments[2] - moments[1] - moments[0]))
        if not np.isfinite(moments).all() or not np.isfinite(excess):
            raise ValueError(f"nonfinite principal inertia for {name}")
        tolerance = max(1e-12, moments[2] * 1e-9)
        result[name] = {
            "mass_kg": mass, "principal_kg_m2": moments.tolist(), "triangle_excess": excess,
            "passed": bool(mass > 0 and moments[0] > 0 and excess <= tolerance),
        }
    return result


def composite(urdf: bytes, link_name: str) -> tuple[float, np.ndarray, np.ndarray]:
    """Compose link and fixed descendants about their shared COM in link axes.

    Preserve even triangle-violating tensors so source revisions can be compared.
    """
    bodies, children = _parse(urdf)
    if link_name not in children:
        raise ValueError(f"unknown link {link_name}")
    stack = [(link_name, np.zeros(3), np.eye(3))]
    parts = []
    while stack:
        name, origin, rotation = stack.pop()
        if name in bodies:
            mass, center, axes, inertia = bodies[name]
            basis = rotation @ axes
            parts.append((mass, origin + rotation @ center, basis @ inertia @ basis.T))
        for child, offset, axes in children[name]:
            stack.append((child, origin + rotation @ offset, rotation @ axes))

    total = sum(m for m, _, _ in parts)
    if total <= 0 or not np.isfinite(total):
        raise ValueError(f"expected positive composite mass for {link_name}")
    com = sum(m * c for m, c, _ in parts) / total
    tensor = np.zeros((3, 3))
    for mass, center, inertia in parts:
        d = center - com
        tensor += inertia + mass * ((d @ d) * np.eye(3) - np.outer(d, d))
    if not np.isfinite(com).all() or not np.isfinite(tensor).all():
        raise ValueError("nonfinite composite inertia")
    return total, com, tensor
