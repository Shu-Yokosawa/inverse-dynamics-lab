import io
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

import experiment_loop as loop
import observation
import observation_study as study
import observation_trial as trial
import score


def test_inputs_are_separated_before_starting_workers(monkeypatch):
    data = io.BytesIO()
    # Accessing this object array under allow_pickle=False would raise.
    signals = dict.fromkeys(("time", "q", "dq", "tau"), np.arange(5))
    np.savez(data, **signals, ddq=np.array([None], dtype=object))
    files = {"train/case_0/slow.npz": data.getvalue(), "validation/case_0/medium.npz": b"test",
             "train/index.json": b"index", "scoring/truth.json": b"private",
             "observation.py": b"", "identify.py": b"", "score.py": b""}

    def check(command, *, cwd, **kwargs):
        root = Path(cwd)
        names = {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}
        if command[-1] == "fit":
            assert names == {"train/case_0/slow.npz", "observation.py", "identify.py"}
            with np.load(root / "train/case_0/slow.npz") as sanitized:
                assert set(sanitized.files) == set(signals)
                for key in signals:
                    np.testing.assert_array_equal(sanitized[key], signals[key])
        else:
            assert names == {"validation/case_0/medium.npz", "score.py"}
            assert kwargs["input"] == b"frozen"
        return subprocess.CompletedProcess(command, 0, stdout=b"frozen")

    monkeypatch.setattr(subprocess, "run", check)
    deadline = time.monotonic() + 10
    payload = study.stage(files, "fit", deadline)
    study.stage(files, "evaluate", deadline, payload)


def example():
    return [{**spec, "estimates": {
        name: {"mass_kg": float(spec["seed"] or 0), "viscosity_Nms": 0.01, "samples": [100, 200]}
        for name in loop.CASES}} for spec in trial.plan()]


def test_registered_comparisons():
    assert trial.CONDITIONS == observation.CONDITIONS
    assert trial.METHODS == observation.METHODS
    rows = example()
    assert len(rows) == 86
    trial.validate(rows)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["method"] == "central" and b == {**a, "method": "savgol"}
    with pytest.raises(ValueError):
        trial.validate(rows[:-1])
    rows[1]["estimates"]["case_2"]["mass_kg"] = float("nan")
    with pytest.raises(ValueError):
        trial.validate(rows)


@pytest.mark.parametrize("role", ["baseline", "candidate"])
def test_divergence_aborts_study(monkeypatch, role):
    monkeypatch.setattr(trial.g1_model, "prepare", lambda: b"model")
    monkeypatch.setattr(trial.m1_data, "load_split", lambda *args: {"case_0": [{}]})
    failures = {role: [{"reason": "divergence"}]}
    monkeypatch.setattr(score, "evaluate", lambda *args: {"angle_rad": {"invalid_windows": failures}})
    with pytest.raises(ValueError, match="replay diverged"):
        trial.evaluate(example())


def scored():
    rows = example()
    for row in rows:
        better = row["method"] == "savgol" and row["condition"].startswith("noise")
        metric = {"candidate": {"all": 0.5 if better else 1.0}, "passed": True}
        row["scores"] = {
            case: {"status": "passed", "angle_rad": metric, "torque_Nm": metric}
            for case in loop.CASES
        }
    return rows


def test_paired_metrics_spread_and_screening():
    summary = study.summarize(scored())
    json.dumps(summary, allow_nan=False)
    assert study.eligible(summary)
    noise = summary["noise_001"]
    assert noise["savgol_wins"] == 10
    assert noise["savgol"]["parameters"]["case_2"]["mass_kg"]["iqr"] == 4.5
    assert noise["savgol"]["torque_Nm"]["change_from_clean"] == -0.5
    assert summary["delay_3"]["central"]["torque_Nm"]["iqr"] is None
    noise["savgol_wins"] = 7
    assert not study.eligible(summary)
    noise["savgol_wins"] = 8
    noise["savgol"]["torque_Nm"]["median"] = 0.9
    assert study.eligible(summary)
    noise["savgol"]["torque_Nm"]["median"] = 0.90001
    assert not study.eligible(summary)
    noise["savgol"]["torque_Nm"]["median"] = 0.9
    summary["clean"]["savgol"]["angle_rad"]["median"] += 1e-9
    assert not study.eligible(summary)


@pytest.mark.parametrize("status", ["held", "failed"])
def test_invalid_angle_never_dropped_from_average(status):
    rows = scored()
    rows[3]["scores"]["case_0"].update(status=status, angle_rad={"invalid_windows": {}})
    summary = study.summarize(rows)
    assert rows[3]["mean"]["angle_rad"] is None
    group = summary["noise_001"]["savgol"]
    assert group["invalid_angle_cases"] == group["statuses"][status] == 1
    assert group["angle_rad"] is None
    assert group["torque_Nm"]["median"] == 0.5
    assert not study.eligible(summary)
