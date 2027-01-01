"""C4 simulation study. Keep wall-clock supervision out of reproducible scores."""

import json
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

import control_study
import experiment_loop as loop
import inertia_score
import inertia_study
import inverse_control
import inverse_study as c3
import mpc_control
import mpc_qp
import pid_trial
from pid_dataset import DT
from trial_record import digest


MODES = ("inverse", "mpc")
FAULTS = {420: "deadline", 450: "solve_error", 480: "invalid"}
REPEATED = {i: "solve_error" for i in (420, 421, 422)}


def tighten(urdf):
    """The simulator reads its actuator limits from the plant URDF."""
    root = ET.fromstring(urdf)
    for joint in root.findall("joint[@type='revolute']"):
        limit = joint.find("limit")
        limit.set("effort", str(min(5., float(limit.get("effort")))))
    return ET.tostring(root)


class Injected:
    """Deterministic solver faults and a virtual clock for the supervisory checks."""

    def __init__(self, planner, faults):
        self.planner = planner
        self.faults = faults
        self.now = 0

    def solve(self, step, *args):
        fault = self.faults.get(step)
        if fault == "solve_error":
            raise mpc_qp.SolveError("injected infeasibility")
        if fault == "invalid":
            return np.full(7, np.nan)
        if fault == "deadline":
            self.now += round(DT * 1e9) + 1
        return self.planner.solve(step, *args)


def timing(times):
    elapsed = (times[:, 1] - times[:, 0]) / 1e6
    return {"median": float(np.median(elapsed)), "p95": float(np.percentile(elapsed, 95)),
            "max": float(elapsed.max()), "deadline_miss_fraction": float((elapsed > DT*1000).mean())}


def trial(folder, report, robot, plant, identified, trajectory, desired, speed, case, mode, test):
    q, dq, ddq = trajectory
    key = f"{test}-{speed}-{case}-{mode}"
    report["current"] = key
    timestamps = []
    guard = None

    def factory(reference, dt, limits):
        nonlocal guard
        start = time.perf_counter_ns()
        if mode == "inverse":
            command = inverse_control.controller(reference, dt, limits, ddq)
        else:
            planner = mpc_qp.Planner(identified, dt, limits, q, dq, ddq)
            clock = time.perf_counter_ns if test == "wall" else None
            if test in ("faults", "stop"):
                planner = Injected(planner, FAULTS if test == "faults" else REPEATED)
                def clock():
                    return planner.now
            guard = mpc_control.Controller(planner, reference, dt, limits, clock=clock)
            command = guard
        report["setup_ms"][key] = (time.perf_counter_ns() - start) / 1e6

        def timed(*args):
            begin = time.perf_counter_ns()
            try:
                return command(*args)
            finally:
                timestamps.append((begin, time.perf_counter_ns()))
        return timed

    try:
        obs = pid_trial.simulate(plant, identified, 0., q, dq, DT, controller_factory=factory)
    except mpc_control.TrialStop:
        if test not in ("stop", "wall"):
            raise
        obs = None
    events = guard.events if guard else []
    row = {"case": case, "speed": speed, "mode": mode, "test": test, "events": events,
           "stopped": obs is None, "fallback_count": len(events) - int(obs is None),
           "applied_steps": len(timestamps) - int(obs is None)}
    times = np.asarray(timestamps)
    np.save(folder / f"{key}-clock.npy", times)
    report["timing_ms"][key] = timing(times)
    if test == "stop" and (obs is not None or events != list(REPEATED.items()) or guard.step != 422):
        raise ValueError("expected two fallback commands followed by a stop")
    if test == "faults" and events != list(FAULTS.items()):
        raise ValueError("unexpected fallback or recovery")
    if obs is not None:
        path = folder / f"{key}.npz"
        np.savez(path, **obs, q_ref=q, dq_ref=dq, ddq_ref=ddq)
        row.update(sha256=digest(path), **c3.metrics(robot, obs, q, desired))
        if test == "tight" and np.abs(obs["tau"]).max() > 5.:
            raise ValueError("reduced effort limit exceeded")
    return row


def summarize(rows):
    cases = tuple(inertia_study.cases())
    table = {(r["speed"], r["case"], r["mode"]): r for r in rows}
    expected = {(s, c, m) for s in c3.DURATIONS for c in cases for m in MODES}
    if len(rows) != len(expected) or set(table) != expected:
        raise ValueError("incomplete C4 trial matrix")
    passed = all(not r["violations"] and not r["events"] for r in rows)
    results = {}
    for speed in c3.DURATIONS:
        errors = {m: np.array([table[speed, c, m]["motion"]["joint_rmse_rad"] for c in cases])
                  for m in MODES}
        means = {m: float(v.mean()) for m, v in errors.items()}
        wins = int(np.count_nonzero(errors["mpc"] < errors["inverse"]))
        saturation_ok = all(
            table[speed, c, "mpc"][part]["saturation_fraction"]
            <= table[speed, c, "inverse"][part]["saturation_fraction"]
            for c in cases for part in ("hold", "motion"))
        passed &= saturation_ok
        if speed == "fast":
            passed &= wins >= 5 and means["mpc"] <= 0.90 * means["inverse"]
        else:
            passed &= means["mpc"] <= 1.05 * means["inverse"]
        results[speed] = {"motion_rmse_rad": means, "improved_cases": wins,
                          "saturation_ok": saturation_ok}
    return {"performance_passed": passed, **results}


def experiment(folder, report, deadline):
    urdf, labels, estimates = c3.prepare_cases(folder, report, deadline)
    robot = pin.buildModelFromXML(urdf.decode())
    report.update(setup_ms={}, checks={})
    for speed in c3.DURATIONS:
        trajectory = c3.reference(speed)
        desired = control_study.hand_poses(robot, trajectory[0])
        for case, parameters in labels.items():
            plant, _ = inertia_study.plant(urdf, *parameters)
            fit = estimates[case]
            identified = inertia_score.rebuild(urdf, fit["payload"], fit["tensor"])

            def run(mode, test):
                loop.remaining(deadline)
                model = tighten(plant) if test == "tight" else plant
                return trial(folder, report, robot, model, identified, trajectory, desired,
                             speed, case, mode, test)

            for mode in MODES:
                report["trials"].append(run(mode, "normal"))
            if speed == "fast" and parameters == (0.18, "rotated"):
                tight = {mode: run(mode, "tight") for mode in MODES}
                if (tight["inverse"]["motion"]["saturation_fraction"] == 0
                        or tight["mpc"]["motion"]["peak_Nm"] < 5 - 1e-6
                        or tight["mpc"]["events"]):
                    raise ValueError("reduced limit did not exercise constrained MPC")
                report["checks"]["tight"] = tight
                for test in ("faults", "stop"):
                    report["checks"][test] = run("mpc", test)
                report["wall"] = run("mpc", "wall")
    report.pop("current")
    report["summary"] = summarize(report["trials"])
    if set(report["checks"]) != {"tight", "faults", "stop"}:
        raise ValueError("missing supervisory checks")
    report["results_sha256"] = loop.fingerprint(
        [report["observations"], estimates, report["trials"], report["checks"], report["summary"]])
    loop.remaining(deadline)


if __name__ == "__main__":
    path, result = c3.run_study("mpc", 16, 240, experiment,
                                ("mpc_control.py", "mpc_qp.py", "mpc_study.py"))
    print(path)
    if not result["completed"]:
        sys.exit(result["error"])
    print(json.dumps(result["summary"], indent=2))
