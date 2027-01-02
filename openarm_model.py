"""Pinned OpenArm v10 bimanual description with both grippers fixed at zero."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

from g1_model import verify


MODEL = Path(__file__).resolve().parent / "models" / "openarm"
REVISIONS = {
    "upstream": "e1e52ce9853650346c0ce047dd371a7fefcbf284",
    "corrected": "53e914a982bcafa8af8901e7dd8be94936d651b0",
}
SIDES = ("left", "right")
NAMES = [f"openarm_{s}_joint{i}" for s in SIDES for i in range(1, 8)]
FINGERS = [f"openarm_{s}_{f}_finger" for s in SIDES for f in SIDES]


def source(variant, directory=MODEL):
    spec = json.loads((directory / "model.json").read_bytes())
    if spec[variant]["revision"] != REVISIONS[variant]:
        raise ValueError("unexpected source revision")
    verify((directory / "LICENSE.txt").read_bytes(), spec["license_sha256"], "OpenArm license")
    path = directory / f"{variant}.urdf"
    data = path.read_bytes()
    verify(data, spec[variant]["expanded_sha256"], path.name)
    return data


def build(data):
    root = ET.fromstring(data)
    fingers = []
    active = []
    for link in root.findall("link"):
        link[:] = link.findall("inertial")
    for joint in root.findall("joint"):
        kind = joint.get("type")
        if kind == "prismatic":
            fingers.append(joint.find("child").get("link"))
            limit = joint.find("limit")
            if not float(limit.get("lower")) <= 0 <= float(limit.get("upper")):
                raise ValueError("finger cannot be fixed at zero")
            joint.set("type", "fixed")
            joint[:] = [v for v in joint if v.tag in ("origin", "parent", "child")]
        elif kind == "revolute":
            active.append(joint.get("name"))
        elif kind != "fixed":
            raise ValueError(f"unexpected joint type {kind}")
    if active != NAMES or sorted(fingers) != sorted(FINGERS):
        raise ValueError("expected left then right and four fingers")
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def description(variant, directory=MODEL):
    """Return bytes for static inspection only, including the rejected baseline."""
    urdf = build(source(variant, directory))
    spec = json.loads((directory / "model.json").read_bytes())
    verify(urdf, spec[variant]["fixed_sha256"], f"{variant} fixed URDF")
    return urdf


def prepare():
    from openarm_inertia import inspect_links

    urdf = description("corrected")
    if not all(row["passed"] for row in inspect_links(urdf).values()):
        raise ValueError("nonphysical OpenArm inertia")
    return urdf


if __name__ == "__main__":
    output = Path(".cache/openarm/v10.urdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(prepare())
    print(output)
