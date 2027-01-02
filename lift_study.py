"""Compare height feedback with height and tilt feedback on a shared load (#29)."""

import json
import sys
from itertools import product

import numpy as np

import experiment_loop as loop
import inverse_study
import lift_dynamics as dyn
import shared_support as support
from trial_record import digest


FRACTIONS = (.25, .5, .75)
DISTURBANCES = ("none", "left", "right")
MODES = ("height", "coordinated")
ERRORS = ("tilt_rmse_rad", "peak_tilt_rad", "relative_rmse_m")


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def peak(x):
    return float(np.max(np.abs(x)))


def score(points, fraction, disturbance, mode, trace):
    for k in ("time", "target", "z", "v", "theta", "omega", "requested", "applied", "down"):
        shape = (1000, 2) if k in ("requested", "applied", "down") else (1001,)
        if trace[k].shape != shape or not np.isfinite(trace[k]).all():
            raise ValueError("invalid lift trace")
    time = trace["time"]
    push = np.zeros_like(trace["down"])
    if disturbance != "none":
        push[425:465, ("left", "right").index(disturbance)] = .30
    if not np.array_equal(push, trace["down"]) or peak(time - .002 * np.arange(1001)) > 1e-12:
        raise ValueError("unexpected time grid or disturbance")
    u = np.clip((time - .25) / 1.20, 0., 1.)
    if peak(trace["target"] - .12 * u**3 * (10 - 15*u + 6*u**2)) > 1e-12:
        raise ValueError("unexpected reference trajectory")

    z, theta = trace["z"], trace["theta"]
    applied, requested = trace["applied"], trace["requested"]
    if not np.array_equal(np.clip(requested, 0., 4.), applied):
        raise ValueError("invalid support clipping")
    clipped = applied != requested
    span = np.linalg.norm(points[1] - points[0])
    static = support.forces(points, fraction, 0., .4)[:, 2]
    # The relative vector rotates, even though the distance between ends stays fixed.
    relative = np.hypot(span * (np.cos(theta) - 1.), span * np.sin(theta))
    return {
        "fraction": fraction, "disturbance": disturbance, "mode": mode,
        "height_rmse_m": rms(z - trace["target"]), "peak_height_error_m": peak(z - trace["target"]),
        "tilt_rmse_rad": rms(theta), "peak_tilt_rad": peak(theta),
        "relative_rmse_m": rms(relative), "peak_end_difference_m": peak(span * np.sin(theta)),
        "final_tilt_rad": float(theta[-1]), "final_omega_rad_s": float(trace["omega"][-1]),
        "first_push_delta_rad": float(theta[426] - theta[425]),
        "static_force_error_N": peak(applied[:125] - static),
        "static_state_error": max(peak(trace[k][:126]) for k in ("z", "theta", "v", "omega")),
        "min_force_N": applied.min(axis=0).tolist(), "max_force_N": applied.max(axis=0).tolist(),
        "clipped_steps": int(clipped.any(axis=1).sum()), "clipped_by_side": clipped.sum(axis=0).tolist(),
        "peak_clip_N": peak(applied - requested),
    }


def summarize(rows):
    matrix = {(r["fraction"], r["disturbance"], r["mode"]): r for r in rows}
    if len(rows) != len(matrix) or set(matrix) != set(product(FRACTIONS, DISTURBANCES, MODES)):
        raise ValueError("incomplete or duplicate lift trials")
    ratios = {k: [] for k in ERRORS}
    failures = []
    for (f, d, mode), row in matrix.items():
        if (row["static_force_error_N"] > 1e-9 or row["static_state_error"] > 1e-9
                or row["clipped_steps"] or row["height_rmse_m"] > .003):
            failures.append([f, d, mode, "static, force or height limits"])
        base = matrix[f, d, "height"]
        if row["height_rmse_m"] - base["height_rmse_m"] > .0001:
            failures.append([f, d, mode, "height degradation"])
        if d == "none":
            if row["peak_tilt_rad"] > 1e-9:
                failures.append([f, d, mode, "unforced rotation"])
            continue
        sign = 1 if d == "left" else -1
        if sign * row["first_push_delta_rad"] <= 0:
            failures.append([f, d, mode, "wrong initial response"])
        if mode == "height":
            if row["tilt_rmse_rad"] <= .001:
                failures.append([f, d, mode, "insufficient disturbance response"])
            continue
        for key in ERRORS:
            if base[key] <= 0 or row[key] > .30 * base[key]:
                failures.append([f, d, mode, key])
            if base[key] > 0:
                ratios[key].append(row[key] / base[key])
    return {
        "passed": not failures, "failures": failures,
        "worst_disturbed_ratio": {k: max(values, default=None) for k, values in ratios.items()},
        "max_height_rmse_m": max(r["height_rmse_m"] for r in rows),
        "max_height_degradation_m": max(r["height_rmse_m"] -
                                        matrix[r["fraction"], r["disturbance"], "height"]["height_rmse_m"]
                                        for r in rows),
        "max_static_force_error_N": max(r["static_force_error_N"] for r in rows),
        "clipped_steps": sum(r["clipped_steps"] for r in rows),
    }


def experiment(folder, report, deadline):
    points = support.setup().points
    span = float(np.linalg.norm(points[1] - points[0]))
    report["config"] = {
        "span_m": span, "mass_kg": dyn.MASS, "gravity_m_s2": dyn.G, "dt_s": dyn.DT,
        "limit_per_hand_N": dyn.LIMIT, "push_steps": [dyn.PUSH_START, dyn.PUSH_END],
        "push_N": .30, "lift_m": .12, "lift_interval_s": [.25, 1.45],
    }
    playback = []
    for f, d, mode in product(FRACTIONS, DISTURBANCES, MODES):
        loop.remaining(deadline)
        trace = dyn.simulate(span, f, d, mode)
        row = score(points, f, d, mode, trace)
        timing = trace.pop("control_ns") / 1e6
        if timing.shape != (1000,) or not np.isfinite(timing).all() or np.any(timing < 0):
            raise ValueError("invalid control timings")
        key = f"{int(100*f)}-{d}-{mode}"
        report["timing_ms"][key] = dict(zip(("median", "p95", "max"),
                                           np.percentile(timing, [50, 95, 100]).tolist(), strict=True))
        path = folder / (key + ".npz")
        np.savez(path, **trace)
        row.update(trace=path.name, trace_sha256=digest(path))
        report["trials"].append(row)
        # Include both edges of the force pulse in 10 ms samples. No force at t=2 s.
        playback.append({k: trace[k][::5].round(9).tolist()
                         for k in ("target", "z", "theta", "applied", "down")})
    report["summary"] = summarize(report["trials"])
    results = {k: report[k] for k in ("config", "trials", "summary")}
    report["results_sha256"] = loop.fingerprint(results)
    template = (loop.ROOT / "lift_view.html").read_text()
    payload = json.dumps(dict(results, playback=playback), allow_nan=False).replace("<", "\\u003c")
    (folder / "lift.html").write_text(template.replace("/*RESULTS*/", payload))


if __name__ == "__main__":
    path, result = inverse_study.run_study("lift", 29, 180, experiment, (
        "lift_study.py", "lift_dynamics.py", "lift_view.html", "shared_support.py",
        "openarm_study.py", "openarm_model.py", "openarm_inertia.py", "models/openarm/model.json",
        "models/openarm/corrected.urdf", "models/openarm/LICENSE.txt"))
    print(path)
    if not result["completed"]:
        sys.exit(result["error"])
    print(json.dumps(result["summary"], indent=2))
    print(path.with_name("lift.html"))
    sys.exit(0 if result["summary"]["passed"] else 2)
