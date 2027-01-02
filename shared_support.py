"""Static point-force support by the two OpenArm hand TCPs, in world axes."""

from dataclasses import dataclass
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pinocchio as pin

import openarm_model
from openarm_study import tcp_offset


G = 9.81


@dataclass(frozen=True)
class State:
    points: np.ndarray
    q: np.ndarray
    effort: np.ndarray
    gravity: np.ndarray
    jacobian: np.ndarray
    model: mj.MjModel
    data: mj.MjData
    wrists: tuple
    mj_points: np.ndarray


def _array(value, shape):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError(f"expected finite real input of shape {shape}")
    return a.astype(float, copy=False)


def _geometry(points):
    points = _array(points, (2, 3))
    delta = points[1] - points[0]
    if abs(delta[2]) > 1e-9 or np.linalg.norm(delta[:2]) <= 1e-9:
        raise ValueError("expected distinct, level TCPs")
    return points


def _load(fraction, mass):
    fraction = _array(fraction, ()).item()
    weight = G * _array(mass, ()).item()
    if not 0 <= fraction <= 1 or not 0 < weight < np.inf:
        raise ValueError("invalid center fraction or mass")
    return fraction, weight


def forces(points, fraction, squeeze, mass=0.4):
    """Return left and right hand forces acting on the object, in newtons."""
    left, right = _geometry(points)
    f, weight = _load(fraction, mass)
    squeeze = _array(squeeze, ()).item()
    if squeeze < 0:
        raise ValueError("negative squeeze")
    axis = right[:2] - left[:2]
    inward = squeeze * (axis / np.linalg.norm(axis))
    return np.array([[*inward, weight * (1 - f)], [*(-inward), weight * f]])


def wrench(points, fraction, hands, mass=0.4):
    """Sum object forces and moments about its center of mass, including gravity."""
    points = _geometry(points)
    f, weight = _load(fraction, mass)
    hands = _array(hands, (2, 3))
    center = points[0] + f * (points[1] - points[0])
    return hands.sum(axis=0) - [0, 0, weight], np.cross(points - center, hands).sum(axis=0)


def setup() -> State:
    """Freeze the joint-range midpoint and independently locate both TCPs."""
    urdf = openarm_model.prepare()
    root = ET.fromstring(urdf)
    robot = pin.buildModelFromXML(urdf.decode())
    model = mj.MjModel.from_xml_string(urdf.decode())
    names = [model.joint(i).name for i in range(model.njnt)]
    if (not (robot.nq == robot.nv == model.nq == model.nv == 14)
            or names != openarm_model.NAMES or names != list(robot.names)[1:]
            or not model.jnt_limited.all() or np.any(model.jnt_type != mj.mjtJoint.mjJNT_HINGE)):
        raise ValueError("unexpected OpenArm joint order")
    bounds = _array(np.column_stack((robot.lowerPositionLimit, robot.upperPositionLimit)), (14, 2))
    effort = _array(robot.effortLimit, (14,)).copy()
    if (np.any(bounds[:, 0] >= bounds[:, 1]) or np.any(effort <= 0)
            or not np.allclose(bounds, model.jnt_range, rtol=0, atol=1e-12)):
        raise ValueError("invalid joint limits")
    q = bounds.mean(axis=1)
    data = mj.MjData(model)
    data.qpos[:] = q
    mj.mj_inverse(model, data)  # qvel = qacc = 0; no hand reaction applied yet.
    if data.nefc or data.ncon or data.warning.number.any() or np.any(data.qfrc_passive):
        raise ValueError("unexpected constraint, warning or passive force")

    pdata = robot.createData()
    gravity = pin.computeGeneralizedGravity(robot, pdata, q).copy()
    pin.framesForwardKinematics(robot, pdata, q)
    points, mj_points, wrists, jacobians = [], [], [], []
    for side in openarm_model.SIDES:
        frame = robot.getFrameId(f"openarm_{side}_hand_tcp")
        if frame >= robot.nframes:
            raise ValueError("missing TCP")
        points.append(pdata.oMf[frame].translation.copy())
        jac = pin.computeFrameJacobian(robot, pdata, q, frame, pin.LOCAL_WORLD_ALIGNED)
        jacobians.append(jac[:3])
        # MuJoCo merges the hand and its TCP into the last movable wrist body.
        wrist = model.body(f"openarm_{side}_link7").id
        wrists.append(wrist)
        offset, _ = tcp_offset(root, side)
        mj_points.append(data.xpos[wrist] + data.xmat[wrist].reshape(3, 3) @ offset)
    points = _geometry(points)
    mj_points = _geometry(mj_points)
    if not np.allclose(points, mj_points, rtol=0, atol=1e-9) or points[0, 1] <= points[1, 1]:
        raise ValueError("TCP positions or side order disagree")
    return State(points, q, effort, gravity, np.vstack(jacobians), model, data,
                 tuple(wrists), mj_points)


def torques(state: State, hands):
    """Unclipped joint torques required to balance gravity and the reaction −F."""
    hands = _array(hands, (2, 3))
    pin_tau = state.gravity + state.jacobian.T @ hands.ravel()
    reaction = np.zeros(14)
    for body, point, force in zip(state.wrists, state.mj_points, hands, strict=True):
        mj.mj_applyFT(state.model, state.data, -force, np.zeros(3), point, body, reaction)
    mj_tau = state.data.qfrc_inverse - reaction
    if not np.isfinite([pin_tau, mj_tau]).all():
        raise ValueError("nonfinite holding torque")
    return pin_tau, mj_tau
