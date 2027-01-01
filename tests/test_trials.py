import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest

import g1_model
import g1_trial
import trial_record as record


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "experiments/g1_smoke.json"


def cli(tmp_path, *args, success=True):
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    result = subprocess.run(
        [sys.executable, ROOT / "lab.py", *args], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=25,
    )
    assert (result.returncode == 0) == success, result
    return result.stdout.strip()


def read_manifest(path):
    return json.loads((path / "manifest.json").read_bytes())


def test_run_replay_compare_without_original_settings(tmp_path):
    source = tmp_path / "experiment.json"
    source.write_bytes(EXAMPLE.read_bytes())
    first = tmp_path / cli(tmp_path, "run", source)
    source.unlink()
    second = tmp_path / cli(tmp_path, "replay", first)
    assert first != second
    meta, cfg, arrays = record.load_run(first)
    assert meta["seed"] == cfg["seed"] and meta["samples"] == cfg["steps"] == 250
    assert meta["sha256"]["config.json"] == record.digest(EXAMPLE)
    assert meta["sha256"]["uv.lock"] == record.digest(ROOT / "uv.lock")
    assert meta["finished_utc"] >= meta["started_utc"]
    assert meta["packages"]["mujoco"]
    assert np.any(arrays["q"] != 0)
    report = json.loads(cli(tmp_path, "compare", first, second))
    assert report == read_manifest(second)["comparison"]
    assert report["passed"] and max(report["max_abs_error"].values()) <= 1e-10


def test_acceleration_and_input_share_the_pre_step_timestamp():
    cfg = record.read_config(EXAMPLE)
    urdf = g1_model.prepare()
    arrays = g1_trial.simulate(urdf, cfg)
    q, dq, ddq = (arrays[key] for key in ("q", "dq", "ddq"))
    np.testing.assert_allclose(np.diff(dq, axis=0), ddq[:-1] * cfg["dt_s"], atol=1e-13, rtol=0)
    np.testing.assert_allclose(np.diff(q, axis=0), dq[1:] * cfg["dt_s"], atol=1e-13, rtol=0)
    model = pin.buildModelFromXML(urdf.decode())
    data = model.createData()
    torque = np.array([pin.rnea(model, data, *state).copy() for state in zip(q, dq, ddq, strict=True)])
    np.testing.assert_allclose(arrays["tau"], torque, atol=1e-8, rtol=0)
    other = g1_trial.simulate(urdf, {**cfg, "seed": cfg["seed"] + 1})
    assert not np.array_equal(arrays["tau"], other["tau"])


@pytest.mark.parametrize(("case", "message"), [
    ("units", "unit mismatch"), ("side", "joint_names"), ("timeout", "exceeded"),
    ("limit", "joint position limit"),
])
def test_invalid_trial_records_nonzero_exit(tmp_path, case, message):
    cfg = record.read_config(EXAMPLE)
    if case == "units":
        cfg["units"]["q"] = "deg"
    elif case == "side":
        cfg["joint_names"] = [name.replace("right_", "left_") for name in cfg["joint_names"]]
    elif case == "limit":
        cfg["q0"][3] = 4.0
    else:
        cfg["timeout_s"] = 0.000001
    config = tmp_path / "experiment.json"
    config.write_text(json.dumps(cfg))
    directory = tmp_path / cli(tmp_path, "run", config, success=False)
    manifest = read_manifest(directory)
    assert manifest["reason"] == ("timeout" if case == "timeout" else "failed")
    assert "git_commit" in manifest
    assert manifest["sha256"]["config.json"] == record.digest(config)
    assert message in manifest["error"]
    assert not (directory / "observations.npz").exists()


def test_reversed_time_rejected_on_replay(tmp_path):
    first = tmp_path / cli(tmp_path, "run", EXAMPLE)
    manifest, _, observations = record.load_run(first)
    observations["time"][[1, 2]] = observations["time"][[2, 1]]
    np.savez(first / "observations.npz", **observations)
    manifest["sha256"]["observations.npz"] = record.digest(first / "observations.npz")
    (first / "manifest.json").write_text(json.dumps(manifest))
    failed = tmp_path / cli(tmp_path, "replay", first, success=False)
    assert "strictly increasing" in read_manifest(failed)["error"]


def test_tampering_and_out_of_tolerance_replay(tmp_path):
    first = tmp_path / cli(tmp_path, "run", EXAMPLE)
    manifest, _, observations = record.load_run(first)
    observations["tau"][1, 3] += 0.1
    archive = first / "observations.npz"
    np.savez(archive, **observations)
    with pytest.raises(ValueError, match="hash mismatch"):
        record.load_run(first)
    # A valid file digest alone must not make an incorrect trajectory pass.
    manifest["sha256"][archive.name] = record.digest(archive)
    (first / "manifest.json").write_text(json.dumps(manifest))
    failed = tmp_path / cli(tmp_path, "replay", first, success=False)
    comparison = read_manifest(failed)["comparison"]
    assert not comparison["passed"]
    assert comparison["max_abs_error"]["tau"] == pytest.approx(0.1)


def test_damaged_archive_is_rejected_before_loading(tmp_path):
    first = tmp_path / cli(tmp_path, "run", EXAMPLE)
    archive = first / "observations.npz"
    archive.write_bytes(archive.read_bytes()[:100])
    with pytest.raises(ValueError, match="hash mismatch"):
        record.load_run(first)
    with pytest.raises(ValueError, match="invalid observation archive"):
        record.observations(first, record.read_config(EXAMPLE))
