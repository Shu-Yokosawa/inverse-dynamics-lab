"""Compare simultaneous and single-arm motion under unilateral payloads."""

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
import pinocchio as pin

import bimanual_model
import bimanual_trial as trial
import com_study
import experiment_loop as loop
import inverse_study as c3
import score
from trial_record import digest


LOADS = {"empty": [0., 0.], "left": [0.12, 0.], "right": [0., 0.12]}
MOTIONS = (*trial.SIDES, "both")
TORQUE_TOL = 1e-6


@dataclass
class Setup:
    models: dict
    names: list
    poses: np.ndarray
    targets: dict
    frames: tuple
    offset: tuple
    kp: tuple | None = None
    kd: tuple | None = None

    def loaded(self, mode, masses):
        return trial.loaded(self.models[mode], masses, frames=self.frames, offset=self.offset)


def g1_setup():
    return Setup({mode: bimanual_model.prepare(mode) for mode in MOTIONS},
                 bimanual_model.names(),
                 np.column_stack((com_study.POSES[::-1] * trial.MIRROR, com_study.POSES)),
                 {motion: trial.reference(motion) for motion in MOTIONS},
                 ("left_rubber_hand", "right_rubber_hand"), (0.08, 0., 0.))


def train(folder, nominal, plant, deadline, *, setup=None):
    if setup is None:
        setup = g1_setup()
    poses = setup.poses
    tau = com_study.holding_torque(plant, poses)
    if np.any(np.abs(tau) > pin.buildModelFromXML(nominal.decode()).effortLimit):
        raise ValueError("excessive static torque")
    path = folder / "static.npz"
    np.savez(path, q=poses, tau=tau, names=setup.names)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "nominal.urdf").write_bytes(nominal)
        (root / "mount.json").write_text(json.dumps(
            {"frames": setup.frames, "offset": setup.offset}, allow_nan=False))
        (root / "static.npz").write_bytes(path.read_bytes())
        (root / "bimanual_fit.py").write_bytes(loop.read_regular(loop.ROOT, "bimanual_fit.py"))
        result = subprocess.run(
            [sys.executable, "-E", "-s", "-B", "bimanual_fit.py"], cwd=root,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, check=True,
            env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            timeout=loop.remaining(deadline))
    masses = json.loads(result.stdout)
    if (not isinstance(masses, list) or len(masses) != 2
            or any(type(x) is not float or not 0 <= x <= 1. for x in masses)):
        raise ValueError("invalid mass estimates")
    (folder / "estimates.json").write_text(json.dumps(masses, allow_nan=False) + "\n")
    return {"mass_kg": masses, "static_sha256": digest(path)}


def predict(urdf, obs, axes=slice(None)):
    robot = pin.buildModelFromXML(urdf.decode())
    if list(robot.names)[1:] != list(obs["names"][axes]):
        raise ValueError("observation order differs from the prediction model")
    data = robot.createData()
    states = (obs[field][:, axes] for field in ("q", "dq", "ddq"))
    return np.array([pin.rnea(robot, data, q, v, a).copy()
                     for q, v, a in zip(*states, strict=True)])


def inverse(urdf, obs):
    model = mj.MjModel.from_xml_string(urdf.decode())
    data = mj.MjData(model)
    torque = np.empty_like(obs["tau"])
    for i in range(len(torque)):
        data.qpos[:], data.qvel[:], data.qacc[:] = obs["q"][i], obs["dq"][i], obs["ddq"][i]
        mj.mj_inverse(model, data)
        if score.check_state(model, data):
            raise ValueError("invalid inverse dynamics state")
        torque[i] = data.qfrc_inverse
    return torque


def maximum(x):
    if not np.isfinite(x).all():
        raise ValueError("nonfinite comparison")
    return float(np.max(np.abs(x)))


def rmse(x):
    return float(np.sqrt(np.mean(x**2)))


def evaluate(nominal, plant, fitted, singles, obs, target, *, detailed=False):
    actual = obs["tau"]
    independent = np.column_stack([predict(singles[s], obs, trial.AXES[s]) for s in trial.SIDES])
    full = predict(plant, obs)
    mujoco = inverse(plant, obs)
    nominal_err = predict(nominal, obs) - actual
    fit_err = predict(fitted, obs) - actual
    result = {
        "engine_max_Nm": maximum(full - mujoco),
        "single_max_Nm": maximum(full - independent),
        "applied_max_Nm": maximum(full - actual),
        "nominal_rmse_Nm": rmse(nominal_err), "fitted_rmse_Nm": rmse(fit_err),
        "clipped_steps": int(np.count_nonzero((obs["tau_requested"] != actual).any(axis=1))),
        "arms": {s: {"motion_rmse_rad": rmse((obs["q"] - target)[c3.HOLD:, axes]),
                     "nominal_rmse_Nm": rmse(nominal_err[:, axes]),
                     "fitted_rmse_Nm": rmse(fit_err[:, axes]),
                     "peak_Nm": maximum(actual[:, axes])}
                 for s, axes in trial.AXES.items()},
    }
    if detailed:
        result.update(
            motion_nominal_Nm=rmse(nominal_err[c3.HOLD:]),
            motion_fitted_Nm=rmse(fit_err[c3.HOLD:]),
            peak_velocity_rad_s=np.abs(obs["dq"]).max(axis=0).tolist(),
            peak_torque_Nm=np.abs(actual).max(axis=0).tolist(),
            clipped_by_axis=(obs["tau_requested"] != actual).sum(axis=0).tolist(),
        )
    return result


def faults(fitted, wrong_mount, obs):
    """Corrupt one channel at a time, keeping the paired measurements unchanged."""
    swap = np.roll(np.arange(14), 7)
    order = np.arange(14)
    order[[0, 1]] = [1, 0]
    fields = ("q", "dq", "ddq")
    expected = predict(fitted, obs)
    actual = obs["tau"]
    if maximum(expected - actual) > TORQUE_TOL:
        raise ValueError("inconsistent clean observations")
    swapped = {**obs, **{k: obs[k][:, swap] for k in fields}}
    errors = {"command_swap": maximum(expected - actual[:, swap]),
              "observation_swap": maximum(predict(fitted, swapped) - actual),
              "joint_order": maximum(expected - actual[:, order]),
              "sign": maximum(expected[:, 0] + actual[:, 0]),
              "mount": maximum(predict(wrong_mount, obs) - actual)}
    if min(errors.values()) <= TORQUE_TOL:
        raise ValueError("undetected bimanual fault")
    return errors


def independence(trials, *, detailed=False):
    comparisons = {}
    for load in LOADS:
        both = trials[load, "both"]
        comparisons[load] = {
            side + "_motion_rad": maximum((both["q"] - trials[load, side]["q"])[:, axes])
            for side, axes in trial.AXES.items()}
        if load == "empty":
            continue
        other = "right" if load == "left" else "left"
        for motion in MOTIONS:
            difference = trials[load, motion]["tau"] - trials["empty", motion]["tau"]
            comparisons[load][motion + "_opposite_Nm"] = maximum(difference[:, trial.AXES[other]])
            comparisons[load][motion + "_loaded_Nm"] = maximum(difference[:, trial.AXES[load]])
            if detailed:
                angle = trials[load, motion]["q"] - trials["empty", motion]["q"]
                comparisons[load][motion + "_opposite_rad"] = maximum(angle[:, trial.AXES[other]])
    return comparisons


def summarize(rows, comparisons, training, *, detailed=False):
    if (len(rows) != 9 or {(r["load"], r["motion"]) for r in rows}
            != {(load, motion) for load in LOADS for motion in MOTIONS}):
        raise ValueError("incomplete bimanual matrix")
    mass_error = max(maximum(np.array(training[k]["mass_kg"]) - LOADS[k]) for k in LOADS)
    errors = {k: max(r[k] for r in rows) for k in ("engine_max_Nm", "single_max_Nm", "applied_max_Nm")}
    passed = mass_error <= 1e-6 and max(errors.values()) <= TORQUE_TOL
    for load in LOADS:
        group = comparisons[load]
        passed &= all(group[s + "_motion_rad"] <= 1e-8 for s in trial.SIDES)
        if load != "empty":
            passed &= all(group[m + "_opposite_Nm"] <= 1e-8 and group[m + "_loaded_Nm"] > 1e-3
                          for m in MOTIONS)
            if detailed:
                passed &= all(group[m + "_opposite_rad"] <= 1e-8 for m in MOTIONS)
    for row in rows:
        delta = row["fitted_rmse_Nm"] - row["nominal_rmse_Nm"]
        passed &= (delta <= TORQUE_TOL if row["load"] == "empty" else delta < 0)
        if detailed:
            delta = row["motion_fitted_Nm"] - row["motion_nominal_Nm"]
            passed &= (delta <= TORQUE_TOL if row["load"] == "empty" else delta < 0)
            passed &= row["clipped_steps"] == 0
    return {"passed": passed, "mass_error_kg": mass_error, **errors}


def experiment(folder, report, deadline):
    run_matrix(folder, report, deadline, g1_setup())


def run_matrix(folder, report, deadline, setup, *, detailed=False):
    nominal = setup.models["both"]
    report["model_sha256"] = {k: sha256(v).hexdigest() for k, v in setup.models.items()}
    training, trials = {}, {}
    report["training"] = training
    for load, truth in LOADS.items():
        root = folder / load
        root.mkdir()
        plant = setup.loaded("both", truth)
        training[load] = train(root, nominal, plant, deadline, setup=setup)
        fitted = setup.loaded("both", training[load]["mass_kg"])
        singles = {s: setup.loaded(s, truth) for s in trial.SIDES}
        for motion in MOTIONS:
            report["current"] = f"{load}-{motion}"
            loop.remaining(deadline)
            targets = setup.targets[motion]
            obs = trial.simulate(plant, fitted, targets, names=setup.names, kp=setup.kp, kd=setup.kd)
            trials[load, motion] = obs
            path = root / f"{motion}.npz"
            np.savez(path, **obs, q_ref=targets[0], dq_ref=targets[1], ddq_ref=targets[2])
            report["trials"].append({"load": load, "motion": motion, "sha256": digest(path),
                                     **evaluate(nominal, plant, fitted, singles, obs, targets[0],
                                                detailed=detailed)})
        if load == "left":
            wrong = setup.loaded("both", training[load]["mass_kg"][::-1])
            report["fault_max_Nm"] = faults(fitted, wrong, trials[load, "both"])
    report.pop("current")
    report["independence"] = independence(trials, detailed=detailed)
    report["summary"] = summarize(report["trials"], report["independence"], training, detailed=detailed)
    report["results_sha256"] = loop.fingerprint([report[k] for k in (
        "model_sha256", "training", "trials", "fault_max_Nm", "independence", "summary")])
    loop.remaining(deadline)


if __name__ == "__main__":
    path, result = c3.run_study("bimanual", 18, 180, experiment, (
        "bimanual_model.py", "bimanual_fit.py", "bimanual_trial.py", "bimanual_study.py",
        "models/g1/bimanual.json", "models/g1/left_arm.csv"))
    print(path)
    if not result["completed"]:
        sys.exit(result["error"])
    print(json.dumps(result["summary"], indent=2))
