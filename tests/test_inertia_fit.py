import json
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pytest

import g1_model
from inertia_fit import fit


URDF = g1_model.prepare()
PAYLOAD = {"mass_kg": 0.14, "com_m": [0.11, -0.02, 0.025]}
TENSOR = np.array([[110, -15, 10], [-15, 135, -6], [10, -6, 143]]) * 1e-6


def synthetic(tensor=TENSOR, mode="full"):
    # Construct an independent rigid body, including its full COM inertia, in MuJoCo.
    root = ET.fromstring(URDF)
    body = ET.SubElement(root, "link", name="test_payload")
    inertial = ET.SubElement(body, "inertial")
    ET.SubElement(inertial, "mass", value=str(PAYLOAD["mass_kg"]))
    ET.SubElement(inertial, "origin", xyz=" ".join(map(str, PAYLOAD["com_m"])))
    ET.SubElement(inertial, "inertia", **{
        f"i{a}{b}": str(tensor[i, j])
        for i, a in enumerate("xyz") for j, b in enumerate("xyz") if i <= j
    })
    joint = ET.SubElement(root, "joint", name="test_mount", type="fixed")
    ET.SubElement(joint, "parent", link="right_rubber_hand")
    ET.SubElement(joint, "child", link="test_payload")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mj.MjData(model)
    time = np.arange(80) * 0.002
    w = np.arange(2.0, 9.0)
    phase = time[:, None] * w + 0.7 * w
    amplitude = np.full(7, 0.3)
    if mode != "full":
        amplitude[:] = 0.0
        if mode == "single":
            amplitude[0] = 0.3
    q = amplitude * np.sin(phase)
    dq = amplitude * w * np.cos(phase)
    ddq = -(w**2) * q
    tau = np.empty_like(q)
    for i in range(len(time)):
        data.qpos[:] = q[i]
        data.qvel[:] = dq[i]
        data.qacc[:] = ddq[i]
        mj.mj_inverse(model, data)
        tau[i] = data.qfrc_inverse
    return dict(time=time, q=q, dq=dq, ddq=ddq, tau=tau)


def test_recovers_signed_components_about_offset_center():
    obs = synthetic()
    trials = [{k: v[s] for k, v in obs.items()} for s in (slice(40), slice(40, None))]
    result = fit(URDF, PAYLOAD, trials)
    json.dumps(result, allow_nan=False)
    np.testing.assert_allclose(result["raw"], TENSOR, atol=1e-12, rtol=0)
    assert result["raw"] == result["tensor"]
    assert not result["corrected"] and result["correction_norm"] == 0.0
    diag = result["diagnostics"]
    assert diag["rank"] == 6 and diag["condition"] <= 100
    assert len(diag["singular_values"]) == 6
    assert min(diag["signal_rms_Nm"]) > diag["threshold_Nm"]


def test_clip_second_moment_to_restore_triangle_inequality():
    # Extrapolate two physical torque records to a positive but nonphysical tensor.
    obs = synthetic(np.diag([1, 1, 1.8]) * 1e-4)
    sphere = synthetic(np.eye(3) * 1e-4)
    obs["tau"] = 2 * obs["tau"] - sphere["tau"]
    result = fit(URDF, PAYLOAD, [obs])
    raw, fixed = np.array(result["raw"]), np.array(result["tensor"])
    np.testing.assert_allclose(raw, np.diag([1, 1, 2.6]) * 1e-4, atol=1e-12, rtol=0)
    assert result["corrected"]
    assert result["correction_norm"] == pytest.approx(np.linalg.norm(fixed - raw))
    second = np.trace(fixed) / 2 * np.eye(3) - fixed
    np.testing.assert_allclose(np.linalg.eigvalsh(second), [1e-9, 1.3e-4, 1.3e-4], atol=1e-13)
    np.testing.assert_array_equal(fixed, fixed.T)


@pytest.mark.parametrize("mode", ["static", "single"])
def test_reject_degenerate_motion(mode):
    with pytest.raises(ValueError, match="insufficient excitation"):
        fit(URDF, PAYLOAD, [synthetic(mode=mode)])


def test_reject_unresolved_payload_and_invalid_samples():
    obs = synthetic()
    with pytest.raises(ValueError, match="payload"):
        fit(URDF, {"mass_kg": 0, "com_m": None}, [obs])
    for trials in [[], [{**obs, "q": obs["q"][:, :-1]}], [{**obs, "time": obs["time"] * 2}],
                   [{**obs, "tau": np.full_like(obs["tau"], np.inf)}]]:
        with pytest.raises(ValueError):
            fit(URDF, PAYLOAD, trials)
