import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pinocchio as pin
import pytest

import check_dynamics as check
import g1_model


@pytest.fixture
def engines():
    urdf = g1_model.prepare()
    model = mj.MjModel.from_xml_string(urdf.decode())
    robot = pin.buildModelFromXML(urdf.decode())
    return urdf, model, robot


def test_same_states_and_hand_pose(engines):
    report = check.compare(*engines)
    assert report["postures"] == 33
    assert report["passed"], report["metrics"]


def test_flipped_elbow_axis_is_detected(engines):
    urdf, _, robot = engines
    root = ET.fromstring(urdf)
    root.find("joint[@name='right_elbow_joint']/axis").set("xyz", "0 -1 0")
    flipped = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    report = check.compare(urdf, flipped, robot)
    assert not report["passed"]
    assert report["metrics"]["axis"]["max"] == pytest.approx(2)
    assert not report["metrics"]["rotation_rad"]["passed"]


def test_inertia_drift_is_invisible_at_rest(engines):
    urdf, model, robot = engines
    elbow = robot.inertias[robot.getJointId("right_elbow_joint")]
    elbow.inertia = elbow.inertia + 0.001 * np.eye(3)
    report = check.compare(urdf, model, robot)
    assert report["metrics"]["gravity_Nm"]["passed"]
    assert not report["metrics"]["dynamic_Nm"]["passed"]
    assert not report["passed"]


@pytest.mark.parametrize("field", ["dof_damping", "dof_frictionloss", "dof_armature"])
def test_unexpected_joint_terms_fail_separately(engines, field):
    urdf, model, robot = engines
    getattr(model, field)[3] = 0.01
    with pytest.raises(ValueError, match=field.removeprefix("dof_")):
        check.compare(urdf, model, robot)


@pytest.mark.parametrize("field", ["damping", "friction", "armature"])
def test_pinocchio_terms_fail_separately(engines, field):
    urdf, model, robot = engines
    values = getattr(robot, field).copy()
    values[3] = 0.01
    setattr(robot, field, values)
    with pytest.raises(ValueError, match=field):
        check.compare(urdf, model, robot)


def test_active_joint_limit_cannot_be_scored(engines, monkeypatch):
    q = np.zeros(7)
    q[3] = engines[1].jnt_range[3, 1] + 0.1
    first = (np.zeros(7), np.ones(7), np.ones(7))
    monkeypatch.setattr(check, "states", lambda limits: [first, (q, np.ones(7), np.ones(7))])
    with pytest.raises(ValueError, match="constraints"):
        check.compare(*engines)


def test_lost_limits_cannot_collapse_the_sampling_range(engines):
    engines[1].jnt_range[:] = 0
    with pytest.raises(ValueError, match="joint limits"):
        check.compare(*engines)


@pytest.mark.parametrize("count", [1, 33])
def test_missing_or_repeated_postures_fail(engines, monkeypatch, count):
    sample = (np.zeros(7), np.ones(7), np.ones(7))
    monkeypatch.setattr(check, "states", lambda limits: [sample] * count)
    with pytest.raises(ValueError, match="distinct postures"):
        check.compare(*engines)


def test_static_only_samples_fail(engines, monkeypatch):
    monkeypatch.setattr(check, "states", lambda limits: [(np.zeros(7),) * 3])
    with pytest.raises(ValueError, match="nonzero velocity and acceleration"):
        check.compare(*engines)
