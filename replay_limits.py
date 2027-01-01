"""Diagnose M1 open-loop limit crossings on the registered train/validation data."""

import csv
import io
import json
import resource
import subprocess
import time
from hashlib import sha256
from importlib.metadata import version
from uuid import uuid4

import mujoco as mj
import numpy as np

import excitation
import experiment_loop as loop
import g1_model
import lab
import m1_data
import replay_checks
import score
from trial_record import digest


DT = score.POLICY["dt_s"]
WIDTH = round(score.POLICY["window_s"] / DT)
VARIANTS = ("nominal", "mass_only", "drag_only", "identified", "nominal_1ms", "identified_1ms")


def crossing(model, velocity, before, after, tau, start, step, sub, parts, *, speed=False):
    """Describe every simultaneous first crossing, using the post-step clock."""
    q, dq = after
    values = dq if speed else q
    lower, upper = (-velocity, velocity) if speed else model.jnt_range.T
    indices = np.flatnonzero((values < lower) | (values > upper))
    if not len(indices):
        return None
    axes = []
    for i in indices:
        high = values[i] > upper[i]
        bound = upper[i] if high else lower[i]
        axes.append({
            "joint": model.joint(int(i)).name, "side": "upper" if high else "lower",
            "limit_rad": None if speed else float(bound),
            "speed_limit_rad_s": float(velocity[i]),
            "excess": float(abs(values[i] - bound)),
            "q_rad": float(q[i]), "dq_rad_s": float(dq[i]),
            "previous_q_rad": float(before[0, i]), "previous_dq_rad_s": float(before[1, i]),
            "drive_Nm": float(tau[i]),
        })
    tick = step * parts + sub + 1
    return {"step": step, "substep": sub, "time_s": tick * DT / parts,
            "elapsed_s": (tick - start * parts) * DT / parts, "axes": axes}


def trace(urdf, drag, obs, speed_limits, parts=1):
    """Collect per-window states including the reset and the final integrated sample."""
    model = mj.MjModel.from_xml_string(urdf.decode())
    model.opt.integrator = mj.mjtIntegrator.mjINT_EULER
    model.opt.timestep = DT / parts
    n = len(obs["time"])
    if not n or n % WIDTH or parts not in (1, 2):
        raise ValueError("expected complete M1 windows and one or two substeps")
    if tuple(speed_limits) != tuple(model.joint(i).name for i in range(model.njnt)):
        raise ValueError("joint order mismatch")
    velocity = np.array(list(speed_limits.values()))
    windows, arrays = [], {}
    for start in range(0, n, WIDTH):
        data = mj.MjData(model)
        data.qpos[:] = obs["q"][start]
        data.qvel[:] = obs["dq"][start]
        if score.check_state(model, data) or np.any(np.abs(data.qvel) > velocity):
            raise ValueError("invalid initial state")
        states = np.empty((WIDTH * parts + 1, 2, model.nv))
        states[0] = data.qpos, data.qvel
        window = {"window": start // WIDTH, "failure": None, "first_speed": None}
        for tick in range(WIDTH * parts):
            step = start + tick // parts
            tau = obs["tau"][step]
            data.qfrc_applied[:] = tau
            elbow = excitation.ELBOW
            resistance = -drag * data.qvel[elbow]
            if resistance * data.qvel[elbow] > 0:
                raise ValueError("elbow drag injects energy")
            data.qfrc_applied[elbow] += resistance
            mj.mj_step(model, data)
            states[tick + 1] = data.qpos, data.qvel
            reason = score.check_state(model, data)
            if reason == "divergence":
                raise ValueError("replay diverged")
            args = (model, velocity, states[tick], states[tick + 1], tau,
                    start, step, tick % parts, parts)
            if window["first_speed"] is None and np.any(np.abs(data.qvel) > velocity):
                window["first_speed"] = crossing(*args, speed=True)
            if reason:
                window["failure"] = {"step": step, "reason": reason,
                                     "position": crossing(*args)}
                break
        arrays[f"window_{start // WIDTH}"] = states[:tick + 2]
        windows.append(window)
    return windows, arrays


def verify(urdf, drag, obs, windows, arrays):
    """Keep the original M1 replay as the authority for 2 ms results."""
    error, failures = score.replay(urdf, drag, obs)
    observed = [{"window": w["window"], "step": w["failure"]["step"],
                 "reason": w["failure"]["reason"]} for w in windows if w["failure"]]
    if failures != observed:
        raise ValueError("failure steps differ from M1")
    if error is not None:
        q = np.vstack([states[:-1, 0] for states in arrays.values()])
        if not np.array_equal(q - obs["q"], error):
            raise ValueError("trajectory differs from M1")


def diagnose(urdf, estimates, files, output, deadline):
    inventory = csv.DictReader(io.StringIO(files["models/g1/right_arm.csv"].decode()))
    speeds = {row["joint"]: float(row["velocity"]) for row in inventory}
    rows = []
    for case in m1_data.CASES:
        mass, drag = score.parameters(estimates[case])
        loaded = excitation.with_payload(urdf, mass)
        kind = {(False, False): "baseline", (True, False): "mass", (False, True): "drag",
                (True, True): "both"}[mass > 0, drag > 0]
        for split in ("train", "validation"):
            for name in m1_data.TRAJECTORIES[split]:
                path = f"{split}/{case}/{name}.npz"
                with np.load(io.BytesIO(files[path]), allow_pickle=False) as data:
                    obs = dict(data)
                entry = {"case": case, "estimated_terms": kind, "split": split,
                         "trajectory": name, "checks": replay_checks.check_inputs(loaded, drag, obs),
                         "variants": {}}
                for variant in VARIANTS:
                    loop.remaining(deadline)
                    parts = 2 if variant.endswith("_1ms") else 1
                    mode = variant.removesuffix("_1ms")
                    model = loaded if mode in ("mass_only", "identified") else urdf
                    b = drag if mode in ("drag_only", "identified") else 0.0
                    windows, arrays = trace(model, b, obs, speeds, parts)
                    if parts == 1 and mode in ("nominal", "identified"):
                        verify(model, b, obs, windows, arrays)
                    trace_file = output / f"{case}-{name}-{variant}.npz"
                    np.savez(trace_file, **arrays)
                    entry["variants"][variant] = {
                        "windows": windows, "sha256": digest(trace_file),
                        "invalid": sum(w["failure"] is not None for w in windows),
                        "speed_exceeded": sum(w["first_speed"] is not None for w in windows),
                    }
                entry["comparable"] = all(entry["variants"][mode]["invalid"] == 0
                                          for mode in ("nominal", "identified"))
                rows.append(entry)
    return rows


def summarize(rows, files, folder):
    """Post-hoc drift at two common instants. Never pool only the surviving windows."""
    totals = {mode: {key: sum(row["variants"][mode][key] for row in rows)
                     for key in ("invalid", "speed_exceeded")} for mode in VARIANTS}
    instants = (50, 100)
    wrist = {}
    for row in rows:
        name, case = row["trajectory"], row["case"]
        raw = files[f"{row['split']}/{case}/{name}.npz"]
        trace_file = folder / f"{case}-{name}-nominal.npz"
        samples = wrist.setdefault(row["estimated_terms"], {i: [] for i in instants})
        with np.load(io.BytesIO(raw)) as obs, np.load(trace_file) as arrays:
            q = obs["q"]
            for i, event in enumerate(row["variants"]["nominal"]["windows"]):
                states = arrays[f"window_{i}"]
                valid = len(states) - int(event["failure"] is not None)
                for step in instants:
                    diff = None
                    if step < valid:
                        diff = states[step, 0, 4:] - q[i * WIDTH + step, 4:]
                    samples[step].append(diff)
    drift = {}
    for kind, samples in wrist.items():
        drift[kind] = {f"{round(step * DT * 1000)}ms": (
            None if any(v is None for v in values) else float(np.sqrt(np.mean(np.square(values))))
        ) for step, values in samples.items()}
    return {"counts": totals, "comparable_trials": sum(row["comparable"] for row in rows),
            "diagnostic_wrist_rms_rad": drift}


def cpu_seconds():
    usage = [resource.getrusage(key) for key in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return sum(r.ru_utime + r.ru_stime for r in usage)


def run():
    start = time.monotonic()
    deadline = start + 60
    raw = loop.read_regular(loop.ROOT, loop.LOCK)
    if sha256(raw).hexdigest() != loop.LOCK_SHA256:
        raise loop.Stop("lock_changed")
    lock = json.loads(raw)
    files = loop.snapshot(loop.ROOT, "standard", lock)
    fit = loop.stage(files, "fit", "both", deadline)
    if set(fit["parameters"]) != set(loop.CASES):
        raise ValueError("incomplete fit")
    folder = loop.ROOT / "runs" / ("limits-" + uuid4().hex[:12])
    if folder.parent.is_symlink():
        raise loop.Stop("forbidden_input")
    folder.mkdir(mode=0o700)
    report = {"issue": 10, "inputs": lock["datasets"]["standard"], "policy": score.POLICY,
              "lock_sha256": loop.LOCK_SHA256, "fit_sha256": loop.fingerprint(fit),
              "completed": False, **lab.provenance()}
    report["packages"]["pin"] = version("pin")
    for name in ("experiment_loop.py", "replay_limits.py", "replay_checks.py", "score.py"):
        report["sha256"][name] = digest(loop.ROOT / name)
    try:
        rows = diagnose(g1_model.prepare(), fit["parameters"], files, folder, deadline)
        report["summary"] = summarize(rows, files, folder)
        loop.remaining(deadline)
        report.update(rows=rows, results_sha256=loop.fingerprint(rows), completed=True)
    except (loop.Stop, ValueError, KeyError, RuntimeError, OSError) as error:
        report["error"] = str(error)
        raise
    finally:
        report.update(elapsed_s=time.monotonic() - start, cpu_s=cpu_seconds())
        path = folder / "report.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(path)


if __name__ == "__main__":
    try:
        run()
    except (loop.Stop, subprocess.SubprocessError, OSError, ValueError, KeyError, RuntimeError) as exc:
        raise SystemExit(f"diagnosis failed: {exc}") from exc
