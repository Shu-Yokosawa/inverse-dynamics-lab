"""Train on static observations only. Both hands have a known attachment point."""

import json
from pathlib import Path

import numpy as np
import pinocchio as pin


def fit(urdf, names, q, tau, *, frames=("left_rubber_hand", "right_rubber_hand"),
        offset=(0.08, 0., 0.)):
    robot = pin.buildModelFromXML(urdf.decode())
    if robot.nv != 14 or list(robot.names)[1:] != list(names):
        raise ValueError("unexpected joint order")
    if (q.ndim != 2 or q.shape[1] != 14 or q.shape != tau.shape or not len(q)
            or not np.isfinite([q, tau]).all()):
        raise ValueError("expected paired finite N x 14 observations")
    offset = np.asarray(offset, dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all() or len(frames) != 2:
        raise ValueError("invalid attachment geometry")
    hands = [robot.getFrameId(name) for name in frames]
    if max(hands) >= robot.nframes or len(set(hands)) != 2:
        raise ValueError("missing hand frame")
    for hand, last_joint in zip(hands, (7, 14), strict=True):
        if robot.frames[hand].parentJoint != last_joint:
            raise ValueError("attachment does not follow the expected wrist")
    data = robot.createData()
    regression = np.empty((len(q), 14, 2))
    residual = np.empty_like(tau, dtype=float)
    for i, pose in enumerate(q):
        residual[i] = tau[i] - pin.computeGeneralizedGravity(robot, data, pose)
        pin.framesForwardKinematics(robot, data, pose)
        for j, hand in enumerate(hands):
            force = -data.oMf[hand].rotation.T @ robot.gravity.linear
            moment = np.cross(offset, force)
            jac = pin.computeFrameJacobian(robot, data, pose, hand, pin.LOCAL)
            regression[i, :, j] = jac.T @ np.concatenate((force, moment))
    masses, _, rank, singular = np.linalg.lstsq(regression.reshape(-1, 2), residual.ravel(), rcond=None)
    if rank != 2 or singular[0] > 100 * singular[-1]:
        raise ValueError("insufficient static excitation")
    if not np.isfinite(masses).all() or np.any(masses < -1e-8):
        raise ValueError("invalid estimated mass")
    masses[masses < 1e-8] = 0.
    return masses.tolist()


if __name__ == "__main__":
    path = Path("mount.json")
    mount = json.loads(path.read_bytes()) if path.exists() else {}
    with np.load("static.npz") as obs:
        print(json.dumps(fit(Path("nominal.urdf").read_bytes(), obs["names"], obs["q"], obs["tau"], **mount),
                         allow_nan=False))
