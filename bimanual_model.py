"""Prepare the pinned G1 with the left arm, right arm or both arms enabled."""

import argparse
import csv
import io
import json
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path

import g1_model


MODES = ("left", "right", "both")


def _configuration(mode, directory):
    if mode not in MODES:
        raise ValueError(f"unknown arm mode: {mode}")
    spec = json.loads((directory / "model.json").read_bytes())
    manifest = json.loads((directory / "bimanual.json").read_bytes())
    right = spec["active"]
    left = [name.replace("right_", "left_", 1) for name in right]
    if manifest["active"] != left + right:
        raise ValueError("expected left then right in shoulder-to-wrist order")
    return spec, manifest["sha256"][mode], {"left": left, "right": right, "both": left + right}


def names(mode: str = "both", *, directory: Path = g1_model.MODEL) -> list[str]:
    """The ordering of both engines is the left chain followed by the right."""
    _, _, active = _configuration(mode, directory)
    return active[mode]


def _inventory(source, left):
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow([
        "joint", "parent", "child", "xyz", "rpy", "axis", "lower", "upper",
        "velocity", "effort", "mass", "inertial_xyz", "inertial_rpy", *g1_model._TENSOR,
    ])
    attrs = g1_model._attrs
    parent = "torso_link"
    for name in left:
        joint = source.find(f"joint[@name='{name}']")
        if (joint is None or joint.get("type") != "revolute"
                or attrs(joint, "parent", "link") != [parent]):
            raise ValueError(f"invalid left-arm chain at {name}")
        child, = attrs(joint, "child", "link")
        link = source.find(f"link[@name='{child}']")
        writer.writerow([
            name, parent, child, *attrs(joint, "origin", "xyz", "rpy"),
            *attrs(joint, "axis", "xyz"), *attrs(joint, "limit", "lower", "upper", "velocity", "effort"),
            *attrs(link, "inertial/mass", "value"), *attrs(link, "inertial/origin", "xyz", "rpy"),
            *attrs(link, "inertial/inertia", *g1_model._TENSOR),
        ])
        parent = child
    return table.getvalue().encode()


def _build(right: bytes, source, active) -> bytes:
    # Restore the actual URDF joints, never mirrored right-arm parameters.
    robot = ET.fromstring(right)
    for index, node in enumerate(robot):
        if node.tag != "joint":
            continue
        name = node.get("name")
        if name in active:
            robot[index] = source.find(f"joint[@name='{name}']")
        elif node.get("type") != "fixed":
            node.set("type", "fixed")
            node[:] = [tag for tag in node if tag.tag in {"parent", "child", "origin"}]
    if [j.get("name") for j in robot.findall("joint") if j.get("type") != "fixed"] != active:
        raise ValueError("unexpected active joint order")
    ET.indent(robot)
    return ET.tostring(robot, encoding="utf-8", xml_declaration=True)


def prepare(mode: str = "both", *, directory: Path = g1_model.MODEL) -> bytes:
    spec, digest, active = _configuration(mode, directory)
    right = g1_model.prepare(directory)
    model = directory / Path(spec["path"]).name
    data = model.read_bytes()
    g1_model.verify(data, spec["source_sha256"], model.name)
    source = ET.fromstring(data)
    if _inventory(source, active["left"]) != (directory / "left_arm.csv").read_bytes():
        raise ValueError("left_arm.csv does not match the pinned URDF")
    urdf = right if mode == "right" else _build(right, source, active[mode])
    g1_model.verify(urdf, digest, f"{mode} URDF")
    return urdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="both")
    args = parser.parse_args()
    output = Path(".cache/g1") / f"{args.mode}.urdf"
    try:
        urdf = prepare(args.mode)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(urdf)
    except (ValueError, OSError, KeyError, ET.ParseError) as error:
        parser.error(str(error))
    print(f"{output}  sha256={sha256(urdf).hexdigest()}")


if __name__ == "__main__":
    main()
