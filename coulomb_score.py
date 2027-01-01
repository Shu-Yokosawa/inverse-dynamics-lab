"""Evaluate a frozen M2 fit on held-out elbow motion, independently of training."""

import math

import mujoco as mj
import numpy as np

import excitation
import score


FIELDS = (*score.FIELDS, "coulomb_Nm")


def parameters(entry):
    if set(entry) != set(FIELDS):
        raise ValueError("expected mass, viscosity and Coulomb friction")
    fc = entry["coulomb_Nm"]
    if type(fc) not in (int, float) or not math.isfinite(fc) or fc < 0:
        raise ValueError("invalid Coulomb friction")
    return (*score.parameters(entry), fc)


def replay(urdf, drag, fc, obs):
    """Use simulated velocity for both passive terms, resetting once per 0.5 s."""
    if fc == 0:
        return score.replay(urdf, drag, obs)
    model = mj.MjModel.from_xml_string(urdf.decode())
    model.opt.timestep = score.POLICY["dt_s"]
    model.opt.integrator = mj.mjtIntegrator.mjINT_EULER
    width = round(score.POLICY["window_s"] / model.opt.timestep)
    steps = len(obs["time"])
    if not steps or steps % width:
        raise ValueError("incomplete replay window")
    error = np.empty_like(obs["q"])
    failures = []
    for start in range(0, steps, width):
        data = mj.MjData(model)
        data.qpos[:] = obs["q"][start]
        data.qvel[:] = obs["dq"][start]
        for i in range(start, start + width):
            error[i] = data.qpos - obs["q"][i]
            data.qfrc_applied[:] = obs["tau"][i]
            speed = data.qvel[excitation.ELBOW]
            data.qfrc_applied[excitation.ELBOW] -= drag * speed + fc * math.tanh(speed / 0.05)
            mj.mj_step(model, data)
            reason = score.check_state(model, data)
            if reason:
                failures.append({"window": start // width, "step": i, "reason": reason})
                break
    return (None if failures else error), failures


def evaluate(urdf, entry, truth, obs):
    mass, drag, fc = parameters(entry)
    candidate = excitation.with_payload(urdf, mass)
    error = score.torque_error(candidate, drag, obs)
    v = obs["dq"][:, excitation.ELBOW]
    elbow = error[:, excitation.ELBOW]
    elbow += fc * np.tanh(v / 0.05)
    low = np.abs(v) <= 0.05
    if not low.any() or low.all():
        raise ValueError("missing validation speed range")
    angles, failures = replay(candidate, drag, fc, obs)
    if any(f["reason"] == "divergence" for f in failures):
        raise ValueError("candidate diverged")
    errors = {}
    for key in FIELDS:
        diff = entry[key] - truth[key]
        relative = abs(diff) / truth[key] if truth[key] else None
        errors[key] = {"signed": diff, "relative": relative,
                       "within_tolerance": relative <= 0.01 if truth[key] else abs(diff) <= 1e-8}
    return {
        "errors": errors, "torque_Nm": score.rmse(error)["all"],
        "elbow_Nm": float(np.sqrt(np.mean(elbow**2))),
        "elbow_low_Nm": float(np.sqrt(np.mean(elbow[low]**2))),
        "elbow_moving_Nm": float(np.sqrt(np.mean(elbow[~low]**2))),
        "angle_rad": None if failures else score.rmse(angles)["all"], "invalid_windows": failures,
    }


def decision(two, three, present):
    before, after = two["torque_Nm"], three["torque_Nm"]
    if present:
        return before > 0 and after <= 0.8 * before
    return after - before <= 1e-4


def summarize(rows):
    """Group by true friction presence after fitting. Never omit a failed replay."""
    groups = {}
    for source in ("central", "ideal"):
        for present in (False, True):
            subset = [row for row in rows if row["source"] == source and row["present"] == present]
            key = source + ("_with" if present else "_without")
            group = groups[key] = {"count": len(subset), "passed": sum(r["meets_torque"] for r in subset)}
            for mode in ("two", "three"):
                cases = [row[mode] for row in subset]
                values = group[mode] = {}
                for field in ("torque_Nm", "elbow_Nm", "elbow_low_Nm", "elbow_moving_Nm", "angle_rad"):
                    data = [case[field] for case in cases]
                    values[field] = None if None in data else math.fsum(data) / len(data)
                values["invalid_windows"] = sum(len(c["invalid_windows"]) for c in cases)
                values["parameter_errors"] = {}
                for field in FIELDS:
                    errors = [c["errors"][field]["signed"] for c in cases]
                    values["parameter_errors"][field] = {
                        "max_abs": max(map(abs, errors)), "mean": float(np.mean(errors)),
                        "sample_sd": float(np.std(errors, ddof=1)),
                    }
    ideal_ok = all(err["within_tolerance"] for row in rows if row["source"] == "ideal"
                   for err in row["three"]["errors"].values())
    central_ok = all(r["meets_torque"] for r in rows if r["source"] == "central")
    return {"groups": groups, "ideal_recovery": ideal_ok, "candidate": ideal_ok and central_ok}
