import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import excitation
import g1_model
import pid_dataset
import pid_trial
from trial_record import UNITS, digest


@pytest.mark.parametrize("mass,drag", [(0, 0), (0.18, 0), (0, 0.12), (0.18, 0.12)])
def test_pre_step_balance_and_motor_input(mass, drag):
    nominal = g1_model.prepare()
    plant = excitation.with_payload(nominal, mass)
    dt = pid_dataset.DT
    q, dq = pid_dataset.reference("fast")
    obs = pid_trial.simulate(plant, nominal, drag, q, dq, dt)
    np.testing.assert_allclose(obs["time"], np.arange(len(q)) * dt, atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.diff(obs["dq"], axis=0), dt * obs["ddq"][:-1], atol=1e-13)
    np.testing.assert_allclose(np.diff(obs["q"], axis=0), dt * obs["dq"][1:], atol=1e-13)
    matrix, target = excitation.regression(nominal, obs)
    np.testing.assert_allclose(target, matrix @ [mass, drag], rtol=0, atol=1e-6)
    assert excitation.sensitivity(matrix, 1e-10)["identifiable"]
    assert obs["dq"][:, 3].min() < -0.1 and obs["dq"][:, 3].max() > 0.1


def test_clipped_torque_and_anti_windup():
    nominal = g1_model.prepare()
    q = np.zeros((2, 7))
    dq = np.zeros_like(q)
    dq[0, 0] = 12
    obs = pid_trial.simulate(nominal, nominal, 0, q, dq, 0.002)
    assert obs["tau_requested"][0, 0] > 25
    assert obs["tau"][0, 0] == 25
    _, residual = excitation.regression(nominal, obs)
    np.testing.assert_allclose(residual, 0, atol=1e-6)

    model = pid_trial.mj.MjModel.from_xml_string(nominal.decode())
    command = pid_trial._controller(model, 0.002, np.full(7, 25))
    zero = np.zeros(7)
    target = zero.copy()
    target[0] = 1
    before, _ = command(zero, zero, zero, zero)
    for _ in range(100):
        command(zero, zero, target, zero)
    after, _ = command(zero, zero, zero, zero)
    assert after[0] == before[0]


def test_near_zero_and_collinear_columns_are_unidentifiable():
    matrix = np.array([[1., 0.], [0., 1e-14]])
    weak = excitation.sensitivity(matrix, 1e-12)
    assert weak["weak"] == ["viscosity"] and not weak["identifiable"]
    collinear = excitation.sensitivity(np.ones((8, 2)), 1e-12)
    assert collinear["rank"] == 1 and not collinear["identifiable"]


def test_trajectory_splits_are_disjoint():
    names = [name for split in pid_dataset.SPLITS.values() for name in split]
    assert len(names) == len(set(names)) == 4
    trajectories = [pid_dataset.reference(name)[0] for name in names]
    for i, q in enumerate(trajectories):
        assert np.all(q[:250] == q[0])
        assert all(not np.array_equal(q, other) for other in trajectories[:i])


def test_dataset_cli_isolates_truth_and_final_trajectories(tmp_path):
    command = [sys.executable, Path(__file__).resolve().parents[1] / "lab.py", "dataset"]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=70, check=True)
    public = tmp_path / result.stdout.strip()
    private = tmp_path / "scoring" / public.name
    assert private.stat().st_mode & 0o077 == 0
    assert {p.name for p in public.iterdir()} == {"train", "validation"}
    assert json.loads((private / "manifest.json").read_bytes())["reason"] == "completed"
    truth = json.loads((private / "truth.json").read_bytes())
    assert truth["cases"] == pid_dataset.cases(truth["seed"])
    assert {item["label"] for item in truth["cases"].values()} == {
        "baseline", "mass", "viscosity", "both"
    }
    for split, paths in pid_dataset.SPLITS.items():
        folder = (private if split == "final" else public) / split
        index = json.loads((folder / "index.json").read_bytes())
        assert set(index) == {"dt_s", "steps", "units", "joint_names", "nominal_sha256", "files_sha256"}
        files = index["files_sha256"]
        assert set(files) == {f"{case}/{name}" for case in truth["cases"] for name in paths}
        assert {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()} == (
            {"index.json"} | {key + ".npz" for key in files}
        )
        for key, expected in files.items():
            path = folder / f"{key}.npz"
            assert digest(path) == expected
            with np.load(path, allow_pickle=False) as arrays:
                assert set(arrays.files) == set(UNITS)
    report = json.loads((private / "diagnostics.json").read_bytes())
    assert len(report["training"]) == 8
    assert all(item["identifiable"] for item in report["training"].values())
    assert report["static"]["weak"] == ["viscosity"]
    assert not report["static"]["identifiable"]
    assert report["half_step_max_difference"]["q"] > 0

    repeat = command + ["--repeat-from", private]
    replay = subprocess.run(repeat, cwd=tmp_path, capture_output=True, text=True, timeout=70, check=True)
    second = tmp_path / replay.stdout.strip()
    assert second != public
    for split in ("train", "validation"):
        assert digest(second / split / "index.json") == digest(public / split / "index.json")

    (private / "truth.json").write_text("{}")
    corrupt = subprocess.run(repeat, cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert corrupt.returncode != 0 and "truth hash mismatch" in corrupt.stderr
    assert set((tmp_path / "runs").iterdir()) == {public, second}
