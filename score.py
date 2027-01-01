"""Independent M1 scoring. No estimator code runs in this process."""

import argparse
import json
import math
import sys
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
import pinocchio as pin

import excitation
import g1_model
import m1_data
from trial_record import digest, read_arrays


POLICY = {"relative_error": 0.01, "absolute_error": 1e-8, "improvement": 0.20,
          "window_s": 0.5, "dt_s": m1_data.DT}
FIELDS = ("mass_kg", "viscosity_Nms")


def parameters(entry):
    values = tuple(entry[key] for key in FIELDS)
    if not all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in values):
        raise ValueError("expected finite nonnegative mass and viscosity")
    return values


def torque_error(urdf, drag, obs):
    model = pin.buildModelFromXML(urdf.decode())
    data = model.createData()
    predicted = np.empty_like(obs["tau"])
    for i, state in enumerate(zip(obs["q"], obs["dq"], obs["ddq"], strict=True)):
        predicted[i] = pin.rnea(model, data, *state)
    predicted[:, excitation.ELBOW] += drag * obs["dq"][:, excitation.ELBOW]
    return predicted - obs["tau"]


def check_state(model, data):
    if data.warning.number.any() or not np.isfinite([data.qpos, data.qvel, data.qacc]).all():
        return "divergence"
    if data.ncon or data.nefc:
        return "contact_or_constraint"
    if np.any(data.qpos < model.jnt_range[:, 0]) or np.any(data.qpos > model.jnt_range[:, 1]):
        return "joint_limit"
    return None


def replay(urdf, drag, obs):
    """Reset only at window boundaries. Never feed observed velocities to the drag term."""
    model = mj.MjModel.from_xml_string(urdf.decode())
    model.opt.integrator = mj.mjtIntegrator.mjINT_EULER
    model.opt.timestep = POLICY["dt_s"]
    width = round(POLICY["window_s"] / model.opt.timestep)
    count = len(obs["time"])
    if not count or count % width:
        raise ValueError("incomplete replay window")
    error = np.empty_like(obs["q"])
    failures = []
    for start in range(0, count, width):
        data = mj.MjData(model)
        data.qpos[:] = obs["q"][start]
        data.qvel[:] = obs["dq"][start]
        for i in range(start, start + width):
            error[i] = data.qpos - obs["q"][i]
            data.qfrc_applied[:] = obs["tau"][i]
            data.qfrc_applied[excitation.ELBOW] -= drag * data.qvel[excitation.ELBOW]
            mj.mj_step(model, data)
            reason = check_state(model, data)
            if reason:
                failures.append({"window": start // width, "step": i, "reason": reason})
                break
    return (None if failures else error), failures


def rmse(error):
    if not np.isfinite(error).all():
        raise ValueError("nonfinite prediction error")
    with np.errstate(over="raise", invalid="raise"):
        squared = error**2
        return {"all": float(np.sqrt(np.mean(squared))),
                "per_joint": np.sqrt(np.mean(squared, axis=0)).tolist()}


def compare_errors(baseline, candidate, *, unperturbed=False):
    before, after = rmse(baseline), rmse(candidate)
    if unperturbed or before["all"] <= POLICY["absolute_error"]:
        improvement = None
        passed = after["all"] <= POLICY["absolute_error"]
    else:
        improvement = 1 - after["all"] / before["all"]
        passed = improvement >= POLICY["improvement"]
    return {"baseline": before, "candidate": after, "improvement": improvement, "passed": passed}


def parameter_errors(estimated, actual):
    result = {}
    for name, value, target in zip(FIELDS, estimated, actual, strict=True):
        absolute = abs(value - target)
        relative = absolute / target if target else None
        passed = (relative <= POLICY["relative_error"] if target
                  else absolute <= POLICY["absolute_error"])
        result[name] = {"absolute": absolute, "relative": relative, "passed": passed}
    return result


def evaluate(urdf, obs, estimated, actual=None):
    mass, drag = estimated
    candidate = excitation.with_payload(urdf, mass)
    unperturbed = actual == (0.0, 0.0)
    result = {"status": "passed", "reasons": []}
    if actual is not None:
        result["parameters"] = parameter_errors(estimated, actual)
        for name, errors in result["parameters"].items():
            if not errors["passed"]:
                result["reasons"].append(f"{name} error")
    result["torque_Nm"] = compare_errors(
        torque_error(urdf, 0, obs), torque_error(candidate, drag, obs), unperturbed=unperturbed)
    if not result["torque_Nm"]["passed"]:
        result["reasons"].append("torque RMSE")
    base, base_failures = replay(urdf, 0, obs)
    fitted, fitted_failures = replay(candidate, drag, obs)
    if base_failures or fitted_failures:
        result["angle_rad"] = {
            "baseline": rmse(base) if base is not None else None,
            "candidate": rmse(fitted) if fitted is not None else None,
            "improvement": None, "passed": None,
            "invalid_windows": {"baseline": base_failures, "candidate": fitted_failures},
        }
        if any(f["reason"] == "divergence" for f in fitted_failures):
            result["reasons"].append("candidate divergence")
        result["status"] = "held"
    else:
        result["angle_rad"] = compare_errors(base, fitted, unperturbed=unperturbed)
        if not result["angle_rad"]["passed"]:
            result["reasons"].append("angle RMSE")
    if result["reasons"]:
        result["status"] = "failed"
    if base_failures or fitted_failures:
        result["reasons"].append("invalid replay windows")
    return result


def score(private: Path, delta: Path, validation: Path | None = None):
    """Bind a delta to its source data before opening the selected observations."""
    urdf = g1_model.prepare()
    manifest = json.loads((private / "manifest.json").read_bytes())
    hashes = manifest["sha256"]
    if manifest["reason"] != "completed" or hashes["urdf"] != sha256(urdf).hexdigest():
        raise ValueError("incomplete or incompatible dataset")
    raw = delta.read_bytes()
    fit = json.loads(raw)
    if fit["nominal_sha256"] != hashes["urdf"] or fit["train_sha256"] != hashes["train/index.json"]:
        raise ValueError("wrong model or training split")
    if set(fit["cases"]) != set(m1_data.CASES):
        raise ValueError("expected one delta per case")
    estimates = {key: parameters(item) for key, item in fit["cases"].items()}
    split = "validation" if validation is not None else "final"
    candidate_id = sha256(raw).hexdigest()
    scorer_id = digest(Path(__file__))
    if validation is None:
        if "repeat_of" in manifest:
            raise ValueError("a repeated dataset cannot be used for final scoring")
        prior = json.loads((private / "validation-score.json").read_bytes())
        if (prior["status"] not in ("passed", "held") or prior["split"] != "validation"
                or prior["index_sha256"] != hashes["validation/index.json"]
                or prior["policy"] != POLICY or prior["scorer_sha256"] != scorer_id
                or prior["delta_sha256"] != candidate_id):
            raise ValueError("candidate or scoring policy differs from validation")
    control = private / "checks/static.npz"
    if digest(control) != hashes["checks/static.npz"]:
        raise ValueError("static control hash mismatch")
    static = read_arrays(control, {"steps": m1_data.STEPS, "dt_s": m1_data.DT})
    matrix, _ = excitation.regression(urdf, static)
    negative = excitation.sensitivity(matrix, floor_nm=1e-12)
    if negative["weak"] != ["viscosity"]:
        raise ValueError("static control should lack viscosity excitation")
    directory = validation if validation is not None else private / "final"
    if digest(directory / "index.json") != hashes[f"{split}/index.json"]:
        raise ValueError("incorrect evaluation split")
    trials = m1_data.load_split(directory, urdf, split)
    truth = None
    if validation is None:
        if digest(private / "truth.json") != hashes["truth.json"]:
            raise ValueError("truth hash mismatch")
        truth = json.loads((private / "truth.json").read_bytes())["cases"]
    cases = {}
    for case in m1_data.CASES:
        obs, = trials[case]
        actual = parameters(truth[case]) if truth is not None else None
        cases[case] = evaluate(urdf, obs, estimates[case], actual)
        if truth is not None:
            cases[case]["label"] = truth[case]["label"]
    statuses = {case["status"] for case in cases.values()}
    status = "failed" if "failed" in statuses else "held" if "held" in statuses else "passed"
    return {"status": status, "split": split, "dataset": manifest["id"], "policy": POLICY,
            "static_control": negative, "small": manifest.get("small", False),
            "delta_sha256": candidate_id, "scorer_sha256": scorer_id,
            "index_sha256": hashes[f"{split}/index.json"], "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private", type=Path)
    parser.add_argument("delta", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validation", type=Path, metavar="VALIDATION_DIR")
    mode.add_argument("--final", action="store_true")
    args = parser.parse_args()
    path = args.private / ("final-score.json" if args.final else "validation-score.json")
    try:
        with path.open("x" if args.final else "w") as stream:
            try:
                report = score(args.private, args.delta, args.validation)
                payload = json.dumps(report, indent=2, allow_nan=False)
            except Exception as exc:
                report = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                payload = json.dumps(report, indent=2)
            stream.write(payload + "\n")
    except OSError as exc:
        parser.error(str(exc))
    print(f"{report['status']}: {path}", file=sys.stderr)
    return {"passed": 0, "failed": 1, "held": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
