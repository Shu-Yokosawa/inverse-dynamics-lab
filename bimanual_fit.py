"""Train on static observations only. Both hands have a known attachment point."""

import json
from pathlib import Path

import numpy as np
import pinocchio as pin


def fit(urdf, names, q, tau):
    robot = pin.buildModelFromXML(urdf.decode())
    if robot.nv != 14 or list(robot.names)[1:] != list(names):
        raise ValueError("unexpected joint order")
    if (q.ndim != 2 or q.shape[1] != 14 or q.shape != tau.shape or not len(q)
            or not np.isfinite([q, tau]).all()):
        raise ValueError("expected paired finite N x 14 observations")
    hands = [robot.getFrameId(side + "_rubber_hand") for side in ("left", "right")]
    if max(hands) >= robot.nframes:
        raise ValueError("missing hand frame")
    data = robot.createData()
    regression = np.empty((len(q), 14, 2))
    residual = np.empty_like(tau, dtype=float)
    for i, pose in enumerate(q):
        residual[i] = tau[i] - pin.computeGeneralizedGravity(robot, data, pose)
        pin.framesForwardKinematics(robot, data, pose)
        for j, hand in enumerate(hands):
            force = -data.oMf[hand].rotation.T @ robot.gravity.linear
            moment = np.cross([0.08, 0., 0.], force)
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
    with np.load("static.npz") as obs:
        print(json.dumps(fit(Path("nominal.urdf").read_bytes(), obs["names"], obs["q"], obs["tau"]),
                         allow_nan=False))
