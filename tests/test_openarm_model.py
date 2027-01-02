import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import openarm_model as model
import openarm_study as study
from openarm_inertia import inspect_links


def test_expanded_descriptions_differ_only_in_four_finger_tensors():
    raw = ET.fromstring(model.source("upstream"))
    corrected = ET.fromstring(model.source("corrected"))
    for finger in model.FINGERS:
        inertia = raw.find(f"link[@name='{finger}']/inertial/inertia")
        for key in ("ixy", "ixz", "iyz"):
            assert float(inertia.get(key)) == 1e-6
            inertia.set(key, "0")
    assert ET.tostring(raw) == ET.tostring(corrected)


def test_zero_finger_mounts_and_inertias_are_preserved():
    original = ET.fromstring(model.source("corrected"))
    root = ET.fromstring(model.prepare())
    assert not root.findall(".//mesh") and not root.findall(".//collision")
    assert [n.get("name") for n in root.findall("joint[@type='revolute']")] == model.NAMES
    for link in original.findall("link"):
        other = root.find(f"link[@name='{link.get('name')}']")
        for node in link.findall("inertial/*"):
            assert other.find("inertial/" + node.tag).attrib == node.attrib
    for node in original.findall("joint"):
        other = root.find(f"joint[@name='{node.get('name')}']")
        if node.get("type") == "prismatic":
            assert other.get("type") == "fixed"
            assert {v.tag for v in other} == {"parent", "child", "origin"}
        else:
            assert other.get("type") == node.get("type")
        for v in other:
            assert v.attrib == node.find(v.tag).attrib


@pytest.mark.parametrize("file", ["LICENSE.txt", "corrected.urdf", "upstream.urdf"])
def test_tampering_stops_before_loading(tmp_path, file):
    folder = shutil.copytree(model.MODEL, tmp_path / "openarm")
    path = folder / file
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        model.description("upstream" if file == "upstream.urdf" else "corrected", folder)


def test_nonphysical_baseline_never_reaches_dynamics(monkeypatch):
    monkeypatch.setattr(study, "compare", lambda _: pytest.fail("unsafe dynamics call"))
    result = study.evaluate(model.description("upstream"))
    assert set(result["invalid"]) == set(model.FINGERS)
    assert result["dynamics"] is None and not result["passed"]
    links = inspect_links(model.prepare())
    assert len(links) == 23 and all(row["passed"] for row in links.values())


def test_correction_preserves_mass_and_center_and_changes_wrist_products():
    changes = study.wrist_change(model.description("upstream"), model.prepare())
    for data in changes.values():
        assert data["mass_delta_kg"] == 0.
        np.testing.assert_array_equal(data["com_delta_m"], np.zeros(3))
        np.testing.assert_allclose(data["inertia_delta_kg_m2"], 2e-6 * (np.eye(3) - 1), atol=1e-15)


def test_tcp_transform_and_signed_axes():
    root = ET.fromstring(model.prepare())
    for side, sign in zip(model.SIDES, [-1, 1], strict=True):
        xyz, R = study.tcp_offset(root, side)
        np.testing.assert_allclose(xyz, [0., 0., 0.1801], atol=1e-12)
        np.testing.assert_allclose(R, np.eye(3))
        joint = root.find(f"joint[@name='openarm_{side}_joint7']")
        assert joint.find("axis").get("xyz") == f"0 {sign} 0"


def test_sampling_uses_midpoint_and_interior_of_limits():
    bounds = np.tile([0., 2.], (14, 1))
    samples = list(study.states(bounds))
    assert len(samples) == 33
    np.testing.assert_array_equal(samples[0][0], np.ones(14))
    for q, v, a in samples:
        assert np.all((0.2 <= q) & (q <= 1.8))
        assert 0 < np.max(abs(v)) <= 2 and 0 < np.max(abs(a)) <= 5
