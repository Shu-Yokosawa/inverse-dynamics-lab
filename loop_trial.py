"""Fit or evaluate one selection in a separate, runner-staged working directory."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

import g1_model
import m1_data


SELECTIONS = ("both", "slow", "fast")
EXIT_CODES = {"passed": 0, "held": 2, "failed": 1}


def fit(selection: str) -> dict:
    import identify

    urdf = g1_model.prepare()
    train = m1_data.load_split(Path("train"), urdf, "train")
    parameters = {}
    for case in m1_data.CASES:
        trials = train[case]
        if selection != "both":
            trials = [trials[m1_data.TRAJECTORIES["train"].index(selection)]]
        fitted = identify.fit_case(urdf, trials)
        parameters[case] = {key: fitted[key] for key in ("mass_kg", "viscosity_Nms")}
    return {"selection": selection, "parameters": parameters}


def _unique_object(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate JSON key")
    return result


def evaluate(selection: str, candidate: dict) -> dict:
    import score

    if (not isinstance(candidate, dict) or set(candidate) != {"selection", "parameters"}
            or candidate["selection"] != selection):
        raise ValueError("invalid candidate or selection mismatch")
    parameters = candidate["parameters"]
    if not isinstance(parameters, dict) or set(parameters) != set(m1_data.CASES):
        raise ValueError("expected all four cases")
    deltas = {}
    for case, values in parameters.items():
        if not isinstance(values, dict) or set(values) != set(score.FIELDS):
            raise ValueError(f"invalid parameter fields for {case}")
        deltas[case] = score.parameters(values)

    urdf = g1_model.prepare()
    validation = m1_data.load_split(Path("validation"), urdf, "validation")
    cases = {}
    for case in m1_data.CASES:
        observation, = validation[case]
        cases[case] = score.evaluate(urdf, observation, deltas[case])

    statuses = {result["status"] for result in cases.values()}
    status = max(statuses, key=("passed", "held", "failed").index)
    canonical = json.dumps(deltas, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {"selection": selection, "status": status, "cases": cases,
            "delta_sha256": sha256(canonical.encode()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    parser.add_argument("selection", choices=SELECTIONS)
    args = parser.parse_args()
    try:
        if args.stage == "fit":
            result = fit(args.selection)
            exit_code = 0
        else:
            candidate = json.load(sys.stdin, object_pairs_hook=_unique_object)
            result = evaluate(args.selection, candidate)
            exit_code = EXIT_CODES[result["status"]]
        print(json.dumps(result, allow_nan=False))
        return exit_code
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, OverflowError) as error:
        print(f"loop_trial: {error}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
