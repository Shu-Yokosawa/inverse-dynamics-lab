import csv
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import pinocchio as pin
import pytest

import bimanual_model as arms
import g1_model


MODEL = g1_model.MODEL
SOURCE = ET.parse(MODEL / "g1_29dof_mode_11.urdf")


def test_original_right_arm_is_unchanged_and_left_uses_its_own_parameters():
    assert arms.prepare("right") == g1_model.prepare()
    assert arms.names() == arms.names("left") + arms.names("right")
    with (MODEL / "left_arm.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["joint"] for row in rows] == arms.names("left")
    for row in rows:
        joint = SOURCE.find(f"joint[@name='{row['joint']}']")
        link = SOURCE.find(f"link[@name='{row['child']}']")
        assert joint.find("parent").get("link") == row["parent"]
        assert joint.find("child").get("link") == row["child"]
        assert joint.find("origin").attrib == {k: row[k] for k in ("xyz", "rpy")}
        assert joint.find("axis").get("xyz") == row["axis"]
        assert link.find("inertial/mass").get("value") == row["mass"]
        for key, value in link.find("inertial/inertia").items():
            assert value == row[key]


@pytest.mark.parametrize("mode", arms.MODES)
def test_joint_order_limits_and_inertias_in_both_engines(mode):
    urdf = arms.prepare(mode).decode()
    active = arms.names(mode)
    mj_model = mj.MjModel.from_xml_string(urdf)
    robot = pin.buildModelFromXML(urdf)
    assert mj_model.nq == mj_model.nv == robot.nq == robot.nv == len(active)
    assert [mj_model.joint(i).name for i in range(mj_model.njnt)] == list(robot.names)[1:] == active
    assert mj_model.jnt_limited.all()
    for i, name in enumerate(active):
        joint = SOURCE.find(f"joint[@name='{name}']")
        expected = joint.find("limit")
        limits = [float(expected.get(k)) for k in ("lower", "upper", "velocity", "effort")]
        actual = [robot.lowerPositionLimit[i], robot.upperPositionLimit[i],
                  robot.velocityLimit[i], robot.effortLimit[i]]
        np.testing.assert_allclose(actual, limits, atol=1e-12, rtol=0)
        np.testing.assert_allclose(mj_model.jnt_range[i], limits[:2], atol=1e-12, rtol=0)
        # Both engines fold a fixed hand into its last wrist link.
        body = mj_model.body(joint.find("child").get("link"))
        inertia = robot.inertias[i + 1]
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, body.iquat)
        rotation = rotation.reshape(3, 3)
        tensor = rotation @ np.diag(body.inertia) @ rotation.T
        np.testing.assert_allclose(body.mass[0], inertia.mass, rtol=0, atol=1e-12)
        np.testing.assert_allclose(body.ipos, inertia.lever, rtol=0, atol=1e-12)
        np.testing.assert_allclose(tensor, inertia.inertia, rtol=0, atol=1e-12)


@pytest.mark.parametrize("mode", arms.MODES)
def test_fixed_transforms_and_inertial_data_retained(mode):
    result = ET.fromstring(arms.prepare(mode))
    active = arms.names(mode)
    assert not result.findall(".//mesh") and not result.findall(".//collision")
    for tag in ("joint", "link"):
        for original in SOURCE.findall(tag):
            name = original.get("name")
            node = result.find(f"{tag}[@name='{name}']")
            if tag == "joint":
                assert node.get("type") == ("revolute" if name in active else "fixed")
            for path in ("origin", "parent", "child", "inertial/origin", "inertial/mass",
                         "inertial/inertia", "axis", "limit"):
                if path in ("axis", "limit") and name not in active:
                    continue
                expected = original.find(path)
                if expected is not None:
                    assert node.find(path).attrib == expected.attrib


def test_invalid_mode_reordered_arms_and_changed_hashes_rejected(tmp_path):
    folder = shutil.copytree(MODEL, tmp_path / "g1")
    path = folder / "bimanual.json"
    spec = json.loads(path.read_bytes())
    with pytest.raises(ValueError, match="mode"):
        arms.prepare("unknown", directory=folder)
    path.write_text(json.dumps({**spec, "active": arms.names("right") + arms.names("left")}))
    with pytest.raises(ValueError, match="left then right"):
        arms.prepare(directory=folder)
    for mode in arms.MODES:
        path.write_text(json.dumps({**spec, "sha256": {**spec["sha256"], mode: "0" * 64}}))
        with pytest.raises(ValueError, match="SHA-256"):
            arms.prepare(mode, directory=folder)
    path.write_text(json.dumps(spec))
    (folder / "left_arm.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="left_arm.csv"):
        arms.prepare(directory=folder)


def test_export_modes_to_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for mode in arms.MODES:
        monkeypatch.setattr(sys, "argv", ["bimanual_model.py", "--mode", mode])
        arms.main()
        assert Path(f".cache/g1/{mode}.urdf").read_bytes() == arms.prepare(mode)
