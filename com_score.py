"""Rebuild candidate payloads and evaluate them on an independent PID motion."""

import math
import xml.etree.ElementTree as ET

import numpy as np

import excitation
import score


FIXED = [0.08, 0.0, 0.0]
ROUND_OFF = 1e-12  # Same SI tolerance as the isolated fitting process.


def validate(entry):
    if not isinstance(entry, dict) or set(entry) != {"mass_kg", "com_m"}:
        raise ValueError("expected payload mass and center")
    mass, center = entry["mass_kg"], entry["com_m"]
    if type(mass) not in (int, float) or not math.isfinite(mass) or mass < 0:
        raise ValueError("invalid mass")
    if mass == 0 and center is None:
        return
    if (mass <= 0.005 + ROUND_OFF or not isinstance(center, list) or len(center) != 3
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in center)
            or np.linalg.norm(center) > 0.3 + ROUND_OFF):
        raise ValueError("invalid hand-frame center or unresolved payload")


def payload(urdf, entry):
    """Translate the fixed joint, retaining the solid sphere's centroidal inertia."""
    validate(entry)
    if entry["mass_kg"] == 0:
        return urdf
    root = ET.fromstring(excitation.with_payload(urdf, entry["mass_kg"]))
    root.find("joint[@name='payload_mount']/origin").set("xyz", " ".join(map(str, entry["com_m"])))
    return ET.tostring(root)


def evaluate(urdf, candidate, truth, obs):
    model = payload(urdf, candidate)
    torque = score.rmse(score.torque_error(model, 0, obs))
    error, failures = score.replay(model, 0, obs)
    if any(item["reason"] == "divergence" for item in failures):
        raise ValueError("replay diverged")
    diff = None
    if truth["mass_kg"] and candidate["mass_kg"]:
        diff = 1000 * (np.array(candidate["com_m"]) - truth["com_m"])
    return {
        "mass_error_kg": candidate["mass_kg"] - truth["mass_kg"],
        "xyz_error_mm": None if diff is None else diff.tolist(),
        "distance_mm": None if diff is None else float(np.linalg.norm(diff)),
        "torque_Nm": torque["all"], "angle_rad": None if failures else score.rmse(error)["all"],
        "invalid_windows": failures,
    }


def summarize(rows):
    summary = {}
    for condition, repeats in (("clean", 1), ("noisy", 10)):
        all_cases = [r for r in rows if r["condition"] == condition]
        loaded = [r for r in all_cases if r["truth"]["mass_kg"]]
        empty = [r for r in all_cases if not r["truth"]["mass_kg"]]
        if len(loaded) != 15 * repeats or len(empty) != repeats:
            raise ValueError("incomplete comparison")
        if any(r["free"]["distance_mm"] is None for r in loaded):
            raise ValueError("unresolved center for a loaded case")
        distances = [r["free"]["distance_mm"] for r in loaded]
        xyz = np.array([r["free"]["xyz_error_mm"] for r in loaded])
        shifted = [r for r in loaded if r["truth"]["com_m"] != FIXED]
        centered = [r for r in loaded if r["truth"]["com_m"] == FIXED]
        stats = summary[condition] = {
            "max_mass_relative": max(abs(r["free"]["mass_error_kg"]) / r["truth"]["mass_kg"]
                                     for r in loaded),
            "max_distance_mm": max(distances), "p95_distance_mm": float(np.percentile(distances, 95)),
            "xyz_bias_mm": xyz.mean(axis=0).tolist(), "xyz_sd_mm": xyz.std(axis=0, ddof=1).tolist(),
            "xyz_max_abs_mm": np.abs(xyz).max(axis=0).tolist(),
            "empty_false_positives": sum(r["free"]["mass_error_kg"] > 0 for r in empty),
            "shifted_count": len(shifted),
            "shifted_pass": sum(r["fixed"]["torque_Nm"] > 0 and
                                r["free"]["torque_Nm"] <= 0.8 * r["fixed"]["torque_Nm"]
                                for r in shifted),
            "max_centered_increase_Nm": max(r["free"]["torque_Nm"] - r["fixed"]["torque_Nm"]
                                            for r in centered),
        }
        for name, group in (("shifted", shifted), ("centered", centered), ("empty", empty)):
            stats[name] = {}
            for method in ("fixed", "free"):
                values = [r[method] for r in group]
                invalid = sum(len(v["invalid_windows"]) for v in values)
                stats[name][method] = {
                    "torque_Nm": math.fsum(v["torque_Nm"] for v in values) / len(group),
                    "angle_rad": None if invalid else math.fsum(v["angle_rad"] for v in values) / len(group),
                    "invalid_windows": invalid,
                }
    clean, noisy = summary["clean"], summary["noisy"]
    summary["candidate"] = (clean["max_mass_relative"] <= 0.01 and clean["max_distance_mm"] <= 1
                            and clean["shifted_pass"] == clean["shifted_count"] == 12
                            and clean["max_centered_increase_Nm"] <= 1e-8
                            and clean["empty_false_positives"] == 0)
    summary["noise_within_5mm"] = noisy["p95_distance_mm"] <= 5
    return summary
