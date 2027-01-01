import json
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

from com_fit import fit
from g1_model import prepare


URDF = prepare()
POSES = np.random.default_rng(21).uniform(-0.6, 0.6, (12, 7))


def static_torque(mass, xyz):
    # Independent forward model: place a small rigid body in MuJoCo, at rest.
    root = ET.fromstring(URDF)
    if mass:
        body = ET.SubElement(root, "link", name="test_weight")
        inertial = ET.SubElement(body, "inertial")
        ET.SubElement(inertial, "mass", value=str(mass))
        ET.SubElement(inertial, "inertia", ixx="1e-5", iyy="1e-5", izz="1e-5",
                      ixy="0", ixz="0", iyz="0")
        joint = ET.SubElement(root, "joint", name="test_mount", type="fixed")
        ET.SubElement(joint, "parent", link="right_rubber_hand")
        ET.SubElement(joint, "child", link="test_weight")
        ET.SubElement(joint, "origin", xyz=" ".join(map(str, xyz)))
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mj.MjData(model)
    tau = np.empty_like(POSES)
    for i, q in enumerate(POSES):
        data.qpos[:] = q
        mj.mj_forward(model, data)
        tau[i] = data.qfrc_bias
    return tau


@pytest.mark.parametrize("center", [(0.08, 0, 0), (0.13, -0.024, 0.037), (0.06, 0.02, -0.04)])
def test_recover_mass_and_signed_hand_coordinates(center):
    result = fit(URDF, POSES, static_torque(0.12, center))
    json.dumps(result, allow_nan=False)
    assert result["free"]["mass_kg"] == pytest.approx(0.12, abs=1e-12)
    np.testing.assert_allclose(result["free"]["com_m"], center, rtol=0, atol=1e-12)
    assert result["fixed"]["com_m"] == [0.08, 0, 0]
    if center == (0.08, 0, 0):
        assert result["fixed"]["mass_kg"] == pytest.approx(0.12, abs=1e-12)
    stats = result["diagnostics"]
    assert stats["rank"] == 4 and stats["condition"] <= 100
    assert len(stats["singular_values"]) == 4
    assert min(stats["signal_rms_Nm"]) > stats["threshold_Nm"]


@pytest.mark.parametrize("mass", [0, 0.003, 0.005])
def test_unloaded_has_no_defined_center(mass):
    result = fit(URDF, POSES, static_torque(mass, (0.08, 0, 0)))
    assert result["fixed"] == result["free"] == {"mass_kg": 0.0, "com_m": None}


def test_reject_unphysical_models():
    nominal = static_torque(0, None)
    with pytest.raises(ValueError, match="mass"):
        fit(URDF, POSES, 2 * nominal - static_torque(0.1, (0.08, 0, 0)))
    with pytest.raises(ValueError, match="distance"):
        fit(URDF, POSES, static_torque(0.1, (0.31, 0, 0)))


def test_reject_uninformative_and_malformed_samples():
    for q in [POSES[:1], np.repeat(POSES[:1], 5, axis=0), POSES[0] + POSES * 1e-6]:
        with pytest.raises(ValueError, match="distinct|condition|rank"):
            fit(URDF, q, np.zeros_like(q))
    for invalid in [POSES[:, :-1], POSES[:-1], np.full_like(POSES, np.nan)]:
        with pytest.raises(ValueError):
            fit(URDF, POSES, invalid)
