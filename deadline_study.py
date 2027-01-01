"""Compare MPC delivery policies with synthetic and locally timed stage costs."""

import json
import sys
from time import perf_counter_ns

import mujoco as mj
import numpy as np
import pinocchio as pin

import experiment_loop as loop
import inertia_score
import inertia_study
import inverse_study as c3
import mit_control
import mpc_qp
from deadline_control import Costs, MODES, PERIOD, Timeline
from deadline_plant import Plant
from pid_dataset import DT
from trial_record import digest


SCENARIOS = {
    "normal": {},
    "edges": {
        400: Costs(planning=1_600_000), 450: Costs(planning=1_600_001),
        500: Costs(send_mpc=1_500_000), 550: Costs(send_mpc=1_500_001),
        600: Costs(send_mpc=1_600_000), 650: Costs(send_mpc=1_600_001),
    },
    "late": {
        420: Costs(send_mpc=2_200_000), 580: Costs(planning=2_100_000),
        740: Costs(observation=1_700_000), 900: Costs(check=1_900_000),
    },
    "stop": {step: Costs(send_mpc=2_200_000) for step in (420, 421, 422)},
}
REPEATS = 3


def compute(plant, planner, fallback, step, target, velocity, previous, effort):
    """Profile both possible commands. The timeline charges only the scheduled stages."""
    start = perf_counter_ns()
    q, dq = plant.observe()
    observed = perf_counter_ns()
    _, pd = fallback(q, dq, target, velocity)
    pd_ready = perf_counter_ns()
    pd = pd.copy()
    copied = perf_counter_ns()
    try:
        u = planner.solve(step, q, dq, previous if step else None)
    except (mpc_qp.SolveError, np.linalg.LinAlgError, FloatingPointError):
        u = None
    solved = perf_counter_ns()
    if u is not None and (u.shape != (7,) or not np.isfinite(u).all() or (np.abs(u) > effort).any()):
        u = None
    checked = perf_counter_ns()
    mpc = None if u is None else u.copy()
    sent = perf_counter_ns()
    costs = Costs(observed - start, pd_ready - observed, solved - copied, checked - solved,
                  sent - checked, copied - pd_ready)
    return q, dq, mpc, pd, costs


def score(trace, target):
    kinds = trace["kind"]
    stopped = bool(kinds[-1] == "stop")
    n = len(kinds) - int(stopped)
    current = np.isin(kinds, ["mpc", "pd"])
    if (not np.array_equal(trace["selected_step"][current], np.flatnonzero(current))
            or not np.array_equal(trace["release_ns"], np.arange(len(kinds)) * PERIOD)
            or np.any(trace["delay_ns"][current] > PERIOD)):
        raise ValueError("expired command")
    for source in ("mpc", "pd"):
        mask = kinds == source
        arrival = trace[source + "_arrival_ns"][mask]
        if (np.any(arrival < trace["release_ns"][mask])
                or np.any(arrival > trace["applied_ns"][mask])
                or not np.array_equal(trace["applied"][mask], trace[source + "_torque"][mask])):
            raise ValueError("invalid command delivery")
    used = kinds == "mpc"
    if (not trace["mpc_valid"][used].all()
            or np.any(trace["checked_ns"][used] > trace["cutoff_ns"][used])):
        raise ValueError("rejected solution was applied")
    held = kinds == "hold"
    if (not np.array_equal(trace["previous"][1:], trace["applied"][:-1])
            or not np.array_equal(trace["previous"][held], trace["applied"][held])):
        raise ValueError("broken torque history")
    applied = trace["delay_ns"][current] / 1e6
    delta = trace["q"][c3.HOLD:n] - target[c3.HOLD:n]
    return {
        "stopped": stopped, "cycles": n,
        "motion_rmse_rad": float(np.sqrt(np.mean(delta**2))) if delta.size and not stopped else None,
        "fallback_count": int((kinds == "pd").sum()),
        "fallback_fraction": float((kinds[:n] == "pd").mean()),
        "misses": int(held.sum()), "miss_fraction": float(held.sum() / n),
        "discarded": int(trace["discarded"].sum()),
        "delay_ms": dict(zip(("median", "p95", "max"), np.percentile(applied, [50, 95, 100]).tolist()))
        if applied.size else None,
    }


def trial(folder, mode, scenario, model, identified, trajectory, effort):
    q_ref, dq_ref, _ = trajectory
    plant = Plant(model, q_ref[0])
    planner = mpc_qp.Planner(identified, DT, effort, *trajectory)
    fallback = mit_control.controller(mj.MjModel.from_xml_string(identified.decode()), DT, effort)
    previous = fallback(q_ref[0], dq_ref[0], q_ref[0], dq_ref[0])[1]
    timeline = Timeline(mode)
    rows = []
    for step, (target, velocity) in enumerate(zip(q_ref, dq_ref, strict=True)):
        q, dq, mpc, pd, measured = compute(plant, planner, fallback, step, target, velocity,
                                         previous, effort)
        costs = (SCENARIOS[scenario].get(step, Costs()) if scenario in SCENARIOS else measured)
        applied, event = timeline.dispatch(costs, mpc, pd, previous)
        if event["release_ns"] != plant.time_ns:
            raise ValueError("plant and control release disagree")
        rows.append(dict(**event, **vars(costs), q=q, dq=dq, previous=previous, applied=applied,
                         pd_torque=pd, mpc_valid=mpc is not None,
                         mpc_torque=mpc if mpc is not None else np.zeros(7)))
        if event["kind"] == "stop":
            break
        plant.advance(previous, applied, event["delay_ns"])
        previous = applied
    trace = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    path = folder / f"{mode}-{scenario}.npz"
    np.savez(path, **trace)
    return {"mode": mode, "scenario": scenario, "sha256": digest(path), **score(trace, q_ref)}


def summarize(rows, measured):
    table = {(r["mode"], r["scenario"]): r for r in rows}
    expected = {(m, s) for m in MODES for s in SCENARIOS}
    if len(rows) != len(expected) or set(table) != expected:
        raise ValueError("incomplete synthetic trials")
    for mode in MODES:
        stop = table[mode, "stop"]
        if (not stop["stopped"] or stop["cycles"] != 422
                or any(table[mode, s]["stopped"] for s in ("normal", "edges", "late"))):
            raise ValueError("unexpected stop behavior")
    passed = (all(table["staged", s]["misses"] == 0 for s in ("normal", "edges", "late"))
              and table["staged", "late"]["misses"] < table["sync", "late"]["misses"]
              and table["staged", "normal"]["motion_rmse_rad"]
              <= 1.05 * table["sync", "normal"]["motion_rmse_rad"])
    if (len(measured) != len(MODES) * REPEATS or
            {(r["mode"], r["scenario"]) for r in measured}
            != {(m, f"measured_{i}") for m in MODES for i in range(REPEATS)}):
        raise ValueError("incomplete measured trials")
    averages = {}
    for mode in MODES:
        group = [r for r in measured if r["mode"] == mode]
        complete = all(not r["stopped"] for r in group)
        averages[mode] = {k: float(np.mean([r[k] for r in group])) if complete else None
                          for k in ("miss_fraction", "motion_rmse_rad", "fallback_fraction")}
    sync, staged = averages["sync"], averages["staged"]
    timed_pass = (not any(r["stopped"] for r in measured)
                  and staged["miss_fraction"] < sync["miss_fraction"]
                  and staged["motion_rmse_rad"] <= 1.05 * sync["motion_rmse_rad"])
    return {"synthetic_passed": passed, "measured_passed": timed_pass, "measured_means": averages}


def experiment(folder, report, deadline):
    urdf, labels, estimates = c3.prepare_cases(folder, report, deadline)
    case = next(k for k, pair in labels.items() if pair == (0.18, "rotated"))
    model, _ = inertia_study.plant(urdf, *labels[case])
    fit = estimates[case]
    identified = inertia_score.rebuild(urdf, fit["payload"], fit["tensor"])
    trajectory = c3.reference("fast")
    effort = pin.buildModelFromXML(identified.decode()).effortLimit.copy()
    report["measured"] = []
    report["case"] = case
    for i, scenario in enumerate((*SCENARIOS, *(f"measured_{j}" for j in range(REPEATS)))):
        for mode in (MODES if i % 2 == 0 else reversed(MODES)):
            loop.remaining(deadline)
            report["current"] = f"{mode}-{scenario}"
            row = trial(folder, mode, scenario, model, identified, trajectory, effort)
            report["trials" if scenario in SCENARIOS else "measured"].append(row)
    report.pop("current")
    report["summary"] = summarize(report["trials"], report["measured"])
    report["results_sha256"] = loop.fingerprint(
        [report["observations"], estimates, report["trials"], report["summary"]["synthetic_passed"]])
    loop.remaining(deadline)


if __name__ == "__main__":
    path, result = c3.run_study("deadline", 17, 180, experiment,
                                ("mpc_qp.py", "deadline_control.py", "deadline_plant.py", "deadline_study.py"))
    print(path)
    if not result["completed"]:
        sys.exit(result["error"])
    print(json.dumps(result["summary"], indent=2))
