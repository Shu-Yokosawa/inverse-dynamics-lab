import csv
import io
import json
import shutil
import xml.etree.ElementTree as ET

import mujoco
import pinocchio as pin
import pytest

import g1_model as g1


SPEC = json.loads((g1.MODEL / "model.json").read_bytes())
SOURCE = (g1.MODEL / "g1_29dof_mode_11.urdf").read_bytes()
ACTIVE = SPEC["active"]


def test_only_right_arm_moves_and_all_inertias_survive():
    source = ET.fromstring(SOURCE)
    result = ET.fromstring(g1.prepare())
    assert not result.findall(".//mesh")
    assert not result.findall(".//collision")
    assert not result.findall(".//visual")
    assert [j.get("name") for j in result.findall("joint") if j.get("type") != "fixed"] == ACTIVE
    assert len(result.findall("joint")) == len(source.findall("joint"))
    assert len(result.findall("link")) == len(source.findall("link"))
    for node in source:
        if node.tag not in {"joint", "link"}:
            continue
        other = result.find(f"{node.tag}[@name='{node.get('name')}']")
        assert other is not None
        if node.get("name") in ACTIVE:
            for tag in ("axis", "limit"):
                assert other.find(tag).attrib == node.find(tag).attrib
        elif node.tag == "joint" and node.get("type") == "revolute":
            limit = node.find("limit")
            assert float(limit.get("lower")) <= 0 <= float(limit.get("upper"))
        for tag in ("parent", "child", "origin", "inertial/origin", "inertial/mass",
                    "inertial/inertia"):
            expected = node.find(tag)
            if expected is not None:
                assert other.find(tag).attrib == expected.attrib


def test_both_engines_load_same_seven_axes():
    urdf = g1.prepare().decode()
    mj = mujoco.MjModel.from_xml_string(urdf)
    robot = pin.buildModelFromXML(urdf)
    assert mj.nq == mj.nv == robot.nq == robot.nv == 7
    assert [mj.joint(i).name for i in range(mj.njnt)] == list(robot.names)[1:] == ACTIVE


def test_inventory_matches_right_arm():
    _, table = g1.build(SOURCE, ACTIVE)
    rows = list(csv.DictReader(io.StringIO(table.decode())))
    assert [row["joint"] for row in rows] == ACTIVE
    assert rows[0]["parent"] == "torso_link"
    assert rows[-1]["child"] == "right_wrist_yaw_link"
    for row in rows:
        assert float(row["lower"]) < float(row["upper"])
        for field in ("mass", "velocity", "effort", "ixx", "iyy", "izz"):
            assert float(row[field]) > 0


@pytest.mark.parametrize("names", [
    ACTIVE[::-1], ACTIVE[:-1], ACTIVE[:-1] + [ACTIVE[0]], ["left_shoulder_pitch_joint", *ACTIVE[1:]],
])
def test_wrong_arm_or_order_is_rejected(names):
    with pytest.raises(ValueError):
        g1.build(SOURCE, names)


@pytest.mark.parametrize("name", ["g1_29dof_mode_11.urdf", "LICENSE", "right_arm.csv"])
def test_input_drift_is_rejected(tmp_path, name):
    directory = shutil.copytree(g1.MODEL, tmp_path / "g1")
    path = directory / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match=name):
        g1.prepare(directory)


def test_changed_model_digest_is_rejected(tmp_path):
    directory = shutil.copytree(g1.MODEL, tmp_path / "g1")
    (directory / "model.json").write_text(json.dumps({**SPEC, "fixed_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="fixed-base URDF"):
        g1.prepare(directory)


def test_upstream_drift_does_not_replace_local_data(monkeypatch):
    monkeypatch.setattr(g1, "urlopen", lambda url, timeout: io.BytesIO(b"changed"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        g1.prepare(check_upstream=True)
    assert (g1.MODEL / "g1_29dof_mode_11.urdf").read_bytes() == SOURCE
