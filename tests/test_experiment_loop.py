import json
import os
import subprocess
import time
from hashlib import sha256
from pathlib import Path

import pytest

import experiment_loop as loop
import loop_trial


def result(selection, value=0.1, status="passed"):
    row = {"passed": status == "passed", "candidate": {"all": value}}
    case = {"status": status, "torque_Nm": row, "angle_rad": row}
    return {"status": status, "cases": dict.fromkeys(loop.CASES, case),
            "selection": selection, "delta_sha256": "0" * 64}


@pytest.fixture
def root(tmp_path, monkeypatch):
    # A synthetic allowlist exercises failure handling without any private PID records.
    lock = {"base": "test", "files": {}, "datasets": {"small": {"id": "pid-test"}}}

    def write(name, value):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(value)
        return sha256(value).hexdigest()

    for name in loop.FILES:
        lock["files"][name] = write(name, b"fixture")
    for split, trajectories in (("train", ["slow", "fast"]), ("validation", ["medium"])):
        folder = f"runs/pid-test/{split}"
        hashes = {f"{case}/{name}": write(f"{folder}/{case}/{name}.npz", b"data")
                  for case in loop.CASES for name in trajectories}
        index = json.dumps({"files_sha256": hashes}).encode()
        lock["datasets"]["small"][split] = write(f"{folder}/index.json", index)
    pin = write(loop.LOCK, json.dumps(lock).encode())
    monkeypatch.setattr(loop, "LOCK_SHA256", pin)
    return tmp_path


def test_pins_cover_baseline_and_reviewed_code():
    raw = (loop.ROOT / loop.LOCK).read_bytes()
    assert sha256(raw).hexdigest() == loop.LOCK_SHA256
    files = json.loads(raw)["files"]
    assert set(files) == set(loop.FILES)
    for name, expected in files.items():
        assert sha256((loop.ROOT / name).read_bytes()).hexdigest() == expected


@pytest.mark.parametrize("event,reason", [
    ("score", "scorer_changed"), ("lock", "lock_changed"),
    ("mixed", "split_changed"), ("observation", "observation_changed"),
    ("truth", "forbidden_input"), ("nested_link", "forbidden_input"),
    ("hardlink", "forbidden_input"), ("pipe", "forbidden_input"),
])
def test_unapproved_inputs_stop_before_first_worker(root, monkeypatch, event, reason):
    alias = "small"
    folder = root / "runs/pid-test"
    if event == "score":
        (root / "score.py").write_text("changed")
    elif event == "lock":
        (root / loop.LOCK).write_text("invalid")
    elif event == "mixed":
        (folder / "validation/index.json").write_bytes((folder / "train/index.json").read_bytes())
    elif event == "observation":
        (folder / "train/case_0/slow.npz").write_bytes(b"changed")
    elif event == "truth":
        alias = "scoring/dummy/truth.json"
    elif event == "nested_link":
        (folder / "train").rename(root / "private")
        (folder / "train").symlink_to(root / "private")
    elif event == "hardlink":
        (root / "extra").hardlink_to(folder / "train/index.json")
    else:
        path = folder / "train/case_0/slow.npz"
        path.rename(root / "original")
        os.mkfifo(path)
    monkeypatch.setattr(loop, "stage", lambda *args: pytest.fail("unexpected worker"))
    output, report = loop.run_loop(alias, root)
    assert json.loads(output.read_bytes())["stop_reason"] == reason
    assert report["status"] == "failed" and report["recommendation"] is None


@pytest.mark.parametrize("event,reason,expected", [
    ("timeout", "timeout", 1), ("changed", "scorer_changed", 1),
    ("mismatch", "reproduction_mismatch", 2), ("nonfinite", "invalid_run:ValueError", 1),
    ("plateau", "no_improvement", 6), ("improving", "trial_limit", 6),
    ("held", "no_improvement", 6), ("failed", "no_improvement", 6),
])
def test_bounded_decisions(root, monkeypatch, event, reason, expected):
    calls = []
    if event == "improving":
        monkeypatch.setattr(loop, "PLAN", (*loop.PLAN, "must_not_execute"))

    def worker(files, mode, selection, deadline, payload=None):
        if mode == "fit":
            return {"selection": selection}
        calls.append(selection)
        if event == "timeout":
            raise subprocess.TimeoutExpired("test", 1)
        if event == "changed":
            (root / "score.py").write_bytes(b"changed")
        if event == "mismatch":
            return result(selection, len(calls))
        if event == "nonfinite":
            return result(selection, float("nan"))
        if event == "improving":
            return result(selection, {"both": 3, "slow": 2, "fast": 1}[selection])
        return result(selection, status=event if event in ("failed", "held") else "passed")

    monkeypatch.setattr(loop, "stage", worker)
    path, report = loop.run_loop("small", root)
    assert len(calls) == expected
    assert report["stop_reason"] == reason
    assert json.loads(path.read_bytes())["stop_reason"] == reason
    assert report["recommendation"] == {"plateau": "both", "improving": "fast"}.get(event)
    if event in ("failed", "held"):
        assert report["completed"] and loop.EXIT_CODES[report["status"]] != 0
        assert report["trials"][1]["equivalent_to_baseline"] is None
    if event == "plateau":
        assert report["trials"][1]["equivalent_to_baseline"]


def test_deadline_is_shared_and_worker_timeout_is_real():
    with pytest.raises(loop.Stop, match="timeout"):
        loop.remaining(time.monotonic() - 1)
    with pytest.raises(subprocess.TimeoutExpired):
        loop.stage({"loop_trial.py": b"import time; time.sleep(10)"}, "fit", "slow",
                   time.monotonic() + 0.25)


@pytest.mark.parametrize("mode", ["fit", "evaluate"])
def test_role_specific_directories(monkeypatch, mode):
    def inspect(cmd, **kwargs):
        cwd = Path(kwargs["cwd"])
        for name in ["train", "identify.py"]:
            assert (cwd / name).exists() == (mode == "fit")
        for name in ["validation", "score.py"]:
            assert (cwd / name).exists() == (mode == "evaluate")
        assert not (cwd / "scoring").exists() and not (cwd / "final").exists()
        return subprocess.CompletedProcess(cmd, 0, b'{"selection":"slow","selection":"both"}')

    monkeypatch.setattr(subprocess, "run", inspect)
    names = ["train/index.json", "validation/index.json", "score.py", "identify.py",
             "scoring/truth.json", "final/index.json"]
    with pytest.raises(loop.Stop, match="duplicate_key"):
        loop.stage(dict.fromkeys(names, b""), mode, "slow", time.monotonic() + 10)


@pytest.mark.parametrize("error", ["wrong_selection", "missing_case", "negative", "extra"])
def test_candidate_validation_precedes_loading_validation_data(error, monkeypatch):
    def unexpected_load():
        pytest.fail("invalid candidate reached the validation stage")

    monkeypatch.setattr(loop_trial.g1_model, "prepare", unexpected_load)
    params = {name: {"mass_kg": 0, "viscosity_Nms": 0} for name in loop.CASES}
    candidate = {"selection": "slow", "parameters": params}
    if error == "wrong_selection":
        candidate["selection"] = "fast"
    elif error == "missing_case":
        params.pop("case_1")
    elif error == "negative":
        params["case_2"]["mass_kg"] = -1
    else:
        candidate["input"] = "scoring/dummy/truth.json"
    with pytest.raises(ValueError):
        loop_trial.evaluate("slow", candidate)
