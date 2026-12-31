"""Build a mesh-free, fixed-base G1 URDF and a right-arm inventory."""

import argparse
import csv
import io
import json
import xml.etree.ElementTree as ET
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


MODEL = Path(__file__).resolve().parent / "models" / "g1"
_TENSOR = ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")


def _attrs(node: ET.Element, path: str, *keys: str) -> list[str]:
    element = node.find(path)
    if element is None or not all(k in element.attrib for k in keys):
        raise ValueError(f"{node.get('name')}: missing {path} attributes {keys}")
    return [element.attrib[k] for k in keys]


def build(urdf: bytes, active: list[str]) -> tuple[bytes, bytes]:
    """Keep the seven joints in shoulder-to-wrist order. Return URDF and SI CSV."""
    robot = ET.fromstring(urdf)
    links = {link.get("name"): link for link in robot.findall("link")}
    joints = {joint.get("name"): joint for joint in robot.findall("joint")}
    if len(joints) != len(robot.findall("joint")) or len(links) != len(robot.findall("link")):
        raise ValueError("duplicate link or joint name")
    if set(links) - {child.get("link") for child in robot.findall("joint/child")} != {"pelvis"}:
        raise ValueError("expected pelvis as the only root link")
    if len(active) != 7 or len(set(active)) != 7:
        raise ValueError("expected seven distinct right-arm joints")

    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow([
        "joint", "parent", "child", "xyz", "rpy", "axis", "lower", "upper",
        "velocity", "effort", "mass", "inertial_xyz", "inertial_rpy", *_TENSOR,
    ])
    previous = "torso_link"
    for name in active:
        joint = joints.get(name)
        if not name.startswith("right_") or joint is None or joint.get("type") != "revolute":
            raise ValueError(f"expected a right-arm revolute joint: {name}")
        parent, = _attrs(joint, "parent", "link")
        child, = _attrs(joint, "child", "link")
        if parent != previous or child not in links:
            raise ValueError(f"{name}: expected a joint from {previous} to its child link")
        link = links[child]
        writer.writerow([
            name, parent, child, *_attrs(joint, "origin", "xyz", "rpy"),
            *_attrs(joint, "axis", "xyz"),
            *_attrs(joint, "limit", "lower", "upper", "velocity", "effort"),
            *_attrs(link, "inertial/mass", "value"),
            *_attrs(link, "inertial/origin", "xyz", "rpy"),
            *_attrs(link, "inertial/inertia", *_TENSOR),
        ])
        previous = child

    # At q=0 the joint origin already gives the full parent-to-child transform.
    robot[:] = [node for node in robot if node.tag in {"link", "joint"}]
    for link in links.values():
        link[:] = link.findall("inertial")
    for name, joint in joints.items():
        if name not in active:
            joint.set("type", "fixed")
            joint[:] = [node for node in joint if node.tag in {"parent", "child", "origin"}]
    ET.indent(robot)
    return ET.tostring(robot, encoding="utf-8", xml_declaration=True), table.getvalue().encode()


def verify(data: bytes, digest: str, name: str) -> None:
    actual = sha256(data).hexdigest()
    if actual != digest:
        raise ValueError(f"{name}: SHA-256 mismatch (expected {digest}, found {actual})")


def prepare(directory: Path = MODEL, *, check_upstream: bool = False) -> bytes:
    """Validate the pinned inputs and return the reproducible, mesh-free URDF."""
    spec = json.loads((directory / "model.json").read_bytes())
    source = directory / Path(spec["path"]).name
    data = source.read_bytes()
    verify(data, spec["source_sha256"], source.name)
    verify((directory / "LICENSE").read_bytes(), spec["license_sha256"], "LICENSE")
    if check_upstream:
        base = f"https://raw.githubusercontent.com/{spec['repository']}/{spec['revision']}"
        for path, key in [(spec["path"], "source_sha256"), ("LICENSE", "license_sha256")]:
            with urlopen(f"{base}/{path}", timeout=30) as response:
                verify(response.read(), spec[key], path)

    urdf, inventory = build(data, spec["active"])
    verify(urdf, spec["fixed_sha256"], "fixed-base URDF")
    if inventory != (directory / "right_arm.csv").read_bytes():
        raise ValueError("right_arm.csv does not match the pinned URDF")
    return urdf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-upstream", action="store_true",
                        help="also compare the upstream URDF and license at the pinned commit")
    args = parser.parse_args()
    output = Path(".cache/g1/right_arm.urdf")
    try:
        urdf = prepare(check_upstream=args.check_upstream)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(urdf)
    except (ValueError, OSError, ET.ParseError) as error:
        parser.error(str(error))
    print(f"{output}  sha256={sha256(urdf).hexdigest()}")


if __name__ == "__main__":
    main()
