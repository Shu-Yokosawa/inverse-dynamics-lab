"""Fixed-torso OpenArm static load sharing and internal forces (#28)."""

import json
import sys
from itertools import product

import numpy as np

import experiment_loop as loop
import inverse_study
import openarm_model
import shared_support as support


FRACTIONS = (.25, .5, .75)
SQUEEZES = (0., 2., 4.)
MODES = ("equal", "balanced")
MASS = .40
GRAVITY = 9.81
TOL = 1e-6


def peak(x):
    return float(np.max(np.abs(x)))


def trial(state, fraction, squeeze, mode):
    if mode not in MODES:
        raise ValueError("unknown allocation")
    allocation = .5 if mode == "equal" else fraction
    hands = support.forces(state.points, allocation, squeeze, MASS)
    net, moment = support.wrench(state.points, fraction, hands, MASS)
    tau, independent = support.torques(state, hands)
    # Inject a reaction sign error in the independent calculation.
    _, reversed_tau = support.torques(state, -hands)
    # Swap only vertical supports, preserving each inward force.
    swapped = hands.copy()
    swapped[:, 2] = hands[::-1, 2]
    _, swapped_moment = support.wrench(state.points, fraction, swapped, MASS)
    return {
        "fraction": fraction, "squeeze_N": squeeze, "mode": mode,
        "hands_N": hands.tolist(), "net_N": net.tolist(), "moment_Nm": moment.tolist(),
        "tau_Nm": tau.tolist(), "mj_tau_Nm": independent.tolist(),
        "sign_error_Nm": peak(tau - reversed_tau),
        "swapped_moment_Nm": float(np.linalg.norm(swapped_moment)),
    }


def summarize(rows, points, effort):
    indexed = {(r["fraction"], r["squeeze_N"], r["mode"]): r for r in rows}
    if len(indexed) != len(rows) or set(indexed) != set(product(FRACTIONS, SQUEEZES, MODES)):
        raise ValueError("incomplete trial matrix")
    span = points[1] - points[0]
    distance = float(np.linalg.norm(span))
    direction = span / distance
    weight = MASS * GRAVITY
    errors = dict(force_N=0., moment_Nm=0., internal_force_N=0., internal_moment_Nm=0.,
                  allocation_N=0., engine_Nm=0.)
    equal_faults, swap_faults, sign_faults, changes, ratios = [], [], [], [], []
    for (f, s, mode), r in indexed.items():
        hands, net, moment, tau, mj = (np.asarray(r[k]) for k in
                                     ("hands_N", "net_N", "moment_Nm", "tau_Nm", "mj_tau_Nm"))
        if (hands.shape != (2, 3) or net.shape != (3,) or moment.shape != (3,)
                or tau.shape != (14,) or mj.shape != (14,)):
            raise ValueError("incorrect trial shape")
        if not all(np.isfinite(a).all() for a in
                   (hands, net, moment, tau, mj, r["sign_error_Nm"], r["swapped_moment_Nm"])):
            raise ValueError("nonfinite trial")
        zero = indexed[f, 0., mode]
        errors["engine_Nm"] = max(errors["engine_Nm"], peak(tau - mj))
        errors["force_N"] = max(errors["force_N"], peak(net))
        errors["internal_force_N"] = max(errors["internal_force_N"], peak(net - zero["net_N"]))
        errors["internal_moment_Nm"] = max(errors["internal_moment_Nm"], peak(moment - zero["moment_Nm"]))
        share = f if mode == "balanced" else .5
        vertical = weight * np.array([1 - share, share])
        horizontal = hands - vertical[:, None] * [0., 0., 1.]
        errors["allocation_N"] = max(errors["allocation_N"], peak(horizontal - np.outer([s, -s], direction)))
        # Independent scalar lever-arm prediction, with the left-to-right span as reference.
        expected = (share - f) * weight * np.cross(span, [0., 0., 1.])
        errors["moment_Nm"] = max(errors["moment_Nm"], peak(moment - expected))
        if f != .5:
            if mode == "equal":
                equal_faults.append(float(np.linalg.norm(moment)))
            else:
                swap_faults.append(r["swapped_moment_Nm"])
        sign_faults.append(r["sign_error_Nm"])
        ratios.append(max(peak(tau / effort), peak(mj / effort)))
        if s == 4.:
            changes.extend(peak(arm) for arm in np.split(tau - zero["tau_Nm"], 2))
    passed = (max(errors.values()) <= TOL and min(equal_faults) > .1 and min(swap_faults) > .1
              and min(sign_faults) > .001 and min(changes) > .001 and max(ratios) <= 1.)
    return {"passed": bool(passed), "max_error": errors, "max_effort_fraction": max(ratios),
            "min_arm_change_Nm": min(changes), "min_sign_error_Nm": min(sign_faults),
            "min_offcenter_equal_Nm": min(equal_faults), "min_offcenter_swapped_Nm": min(swap_faults)}


def experiment(folder, report, deadline):
    state = support.setup()
    report["config"] = {
        "mass_kg": MASS, "gravity_m_s2": GRAVITY, "joint_names": openarm_model.NAMES,
        "tcp_m": state.points.tolist(), "q_rad": state.q.tolist(), "effort_Nm": state.effort.tolist(),
    }
    report["trials"] = [trial(state, *case) for case in product(FRACTIONS, SQUEEZES, MODES)]
    report["summary"] = summarize(report["trials"], state.points, state.effort)
    results = {k: report[k] for k in ("config", "trials", "summary")}
    report["results_sha256"] = loop.fingerprint(results)
    if report["summary"]["passed"]:
        template = (loop.ROOT / "support_view.html").read_text()
        payload = json.dumps(results, allow_nan=False).replace("<", "\\u003c")
        (folder / "support.html").write_text(template.replace("/*RESULTS*/", payload))


if __name__ == "__main__":
    path, result = inverse_study.run_study("shared-support", 28, 60, experiment, (
        "support_study.py", "support_view.html", "shared_support.py", "openarm_model.py",
        "openarm_inertia.py", "openarm_study.py", "models/openarm/model.json", "models/openarm/corrected.urdf",
        "models/openarm/LICENSE.txt"))
    print(path)
    if not result["completed"]:
        sys.exit(result["error"])
    print(json.dumps(result["summary"], indent=2))
    if not result["summary"]["passed"]:
        sys.exit(2)
    print(path.with_name("support.html"))
