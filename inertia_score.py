"""Validate, reload and independently score hand-frame centroidal inertias."""

import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

import com_score
import score


COMPONENTS = ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")
INDICES = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
FLOOR = 1e-9


def matrix(values):
    a = np.asarray(values)
    if (a.shape != (3, 3) or a.dtype.kind not in "iuf" or not np.isfinite(a).all()
            or not np.allclose(a, a.T, atol=1e-14, rtol=0)):
        raise ValueError("expected a finite symmetric inertia")
    return a.astype(float)


def physical(values):
    principal = np.linalg.eigvalsh(matrix(values))
    if principal[0] <= 0 or principal[0] + principal[1] - principal[2] < 2 * FLOOR - 1e-14:
        raise ValueError("nonphysical principal inertias or insufficient triangle margin")
    return principal


def validate(fit):
    com_score.validate(fit["payload"])
    if not fit["payload"]["mass_kg"]:
        raise ValueError("no load to identify")
    diagnostics = fit["diagnostics"]
    if diagnostics["rank"] != 6 or not 1 <= diagnostics["condition"] <= 100:
        raise ValueError("insufficient angular excitation")
    raw, tensor = matrix(fit["raw"]), matrix(fit["tensor"])
    physical(tensor)
    # Independent check in the principal axes of the raw inertia.
    moments, axes = np.linalg.eigh(raw)
    second = moments.sum() / 2 - moments
    clipped = np.maximum(second, FLOOR)
    expected = (axes * (clipped.sum() - clipped)) @ axes.T
    if (fit["corrected"] is not bool(np.any(second < FLOOR))
            or not np.allclose(tensor, expected, rtol=0, atol=1e-14)
            or not math.isclose(fit["correction_norm"], np.linalg.norm(raw - tensor), abs_tol=1e-14)):
        raise ValueError("inconsistent physical correction")


def rebuild(urdf, payload, tensor):
    """URDF products are signed matrix entries. The mounting joint supplies the offset."""
    physical(tensor)
    root = ET.fromstring(com_score.payload(urdf, payload))
    inertia = root.find("link[@name='payload']/inertial/inertia")
    if inertia is None:
        raise ValueError("cannot attach inertia without mass")
    for key, (i, j) in zip(COMPONENTS, INDICES, strict=True):
        inertia.set(key, str(float(tensor[i][j])))
    return ET.tostring(root)


def predict(urdf, obs):
    delta = score.torque_error(urdf, 0, obs)
    # Cross-check Pinocchio against the reloaded MuJoCo model on independent states.
    model = mj.MjModel.from_xml_string(urdf.decode())
    data = mj.MjData(model)
    worst = 0.
    for i in range(0, len(obs["time"]), 25):
        data.qpos[:] = obs["q"][i]
        data.qvel[:] = obs["dq"][i]
        data.qacc[:] = obs["ddq"][i]
        mj.mj_inverse(model, data)
        if score.check_state(model, data):
            raise ValueError("invalid inverse dynamics state")
        err = data.qfrc_inverse - obs["tau"][i] - delta[i]
        worst = max(worst, float(np.max(np.abs(err))))
    if worst > 1e-6:
        raise ValueError(f"reloaded dynamics mismatch: {worst} N m")
    angles, failures = score.replay(urdf, 0, obs)
    if any(f["reason"] == "divergence" for f in failures):
        raise ValueError("replay diverged")
    return {"torque_Nm": score.rmse(delta)["all"], "reload_error_Nm": worst,
            "angle_rad": None if failures else score.rmse(angles)["all"],
            "invalid_windows": failures}


def evaluate(urdf, fit, actual, obs):
    validate(fit)
    base = com_score.payload(urdf, fit["payload"])
    candidate = rebuild(urdf, fit["payload"], fit["tensor"])
    errors = {}
    for name in ("raw", "tensor"):
        diff = matrix(fit[name]) - actual
        errors[name] = {
            "relative": float(np.linalg.norm(diff) / np.linalg.norm(actual)),
            "signed_kg_m2": [float(diff[i, j]) for i, j in INDICES],
            "principal_kg_m2": np.linalg.eigvalsh(fit[name]).tolist(),
        }
    return {"errors": errors, "corrected": fit["corrected"], "correction_norm": fit["correction_norm"],
            "sphere": predict(base, obs), "fitted": predict(candidate, obs)}


def passes(row):
    error = row["errors"]["tensor"]
    if row["source"] == "ideal":
        return (not row["corrected"] and error["relative"] <= 0.01
                and max(map(abs, error["signed_kg_m2"])) <= 1e-8)
    before, after = row["sphere"]["torque_Nm"], row["fitted"]["torque_Nm"]
    if row["geometry"] == "sphere":
        return after - before <= 1e-4
    return error["relative"] <= 0.1 and before > 0 and after <= 0.8 * before


def summarize(rows):
    summary = {}
    for source, count in (("central", 6), ("ideal", 6), ("noisy", 30)):
        subset = [r for r in rows if r["source"] == source]
        if len(subset) != count:
            raise ValueError("incomplete comparison")
        group = summary[source] = {
            "count": count, "corrected": sum(r["corrected"] for r in subset),
            "max_correction_norm": max(r["correction_norm"] for r in subset),
            "passed": sum(passes(r) for r in subset),
        }
        for name, sphere in (("control", True), ("boxes", False)):
            cases = [r for r in subset if (r["geometry"] == "sphere") == sphere]
            errors = [r["errors"]["tensor"] for r in cases]
            relative = [e["relative"] for e in errors]
            components = np.array([e["signed_kg_m2"] for e in errors])
            values = group[name] = {
                "max_relative": max(relative), "median_relative": float(np.median(relative)),
                "max_raw_relative": max(r["errors"]["raw"]["relative"] for r in cases),
                "max_component_error": float(np.abs(components).max()),
                "component_sd": components.std(axis=0, ddof=1).tolist(),
            }
            for mode in ("sphere", "fitted"):
                results = [r[mode] for r in cases]
                invalid = sum(len(v["invalid_windows"]) for v in results)
                values[mode] = {
                    "torque_Nm": math.fsum(v["torque_Nm"] for v in results) / len(results),
                    "angle_rad": None if invalid else math.fsum(v["angle_rad"] for v in results) / len(results),
                    "invalid_windows": invalid,
                }
    summary["candidate"] = summary["central"]["passed"] == summary["ideal"]["passed"] == 6
    by_case = {}
    for case in sorted({r["case"] for r in rows}):
        repeated = [r for r in rows if r["case"] == case and r["source"] == "noisy"]
        if sorted(r["seed"] for r in repeated) != list(range(5)):
            raise ValueError("incomplete noise repeats")
        errors = np.array([r["errors"]["tensor"]["signed_kg_m2"] for r in repeated])
        by_case[case] = errors.std(axis=0, ddof=1).tolist()
    summary["noisy"]["within_case_sd_kg_m2"] = by_case
    return summary
