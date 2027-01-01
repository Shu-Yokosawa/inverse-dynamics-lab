import io
import json
from hashlib import sha256

import numpy as np
import pytest

import control_study as study
import excitation
import g1_model
import pid_dataset
import pid_trial


def test_pid_and_mit_agree_at_both_saturation_limits():
    robot = pid_trial.mj.MjModel.from_xml_string(g1_model.prepare().decode())
    effort = np.arange(1., 8.)
    pid = study.controller("pid_pd", [])(robot, study.DT, effort)
    mit = study.controller("mit_zero", [])(robot, study.DT, effort)
    zero = np.zeros(7)
    for sign in (1, -1, 1, 0):
        args = (zero, zero, np.full(7, sign * 10.), np.full(7, sign))
        a, b = pid(*args), mit(*args)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a[1], sign * effort)


@pytest.mark.parametrize("bad", ["shape", "nonfinite", "unclipped", "wrong_clip"])
def test_plant_validates_controller_output_before_applying_torque(bad):
    urdf = g1_model.prepare()
    target = np.zeros((1, 7))

    def factory(reference, dt, limits):
        demand = limits * 2
        if bad == "shape":
            return lambda *args: (0.0, 0.0)
        if bad == "nonfinite":
            return lambda *args: (np.full(7, np.inf), limits)
        if bad == "unclipped":
            limits[:] = demand
            return lambda *args: (demand, demand)
        return lambda *args: (demand, -limits)

    with pytest.raises(ValueError, match="invalid controller torque at step 0"):
        pid_trial.simulate(urdf, urdf, 0, target, target, study.DT, controller_factory=factory)


def test_torque_clipping_fraction_counts_steps_once():
    target = np.zeros((4, 7))
    req = target.copy()
    req[0, :2], req[1, 2] = (3, -4), 2
    obs = {"q": target + 0.1, "tau_requested": req, "tau": np.clip(req, -1, 1)}
    poses = [study.pin.SE3.Identity()] * len(target)
    result = study.metrics(obs, target, poses, poses)
    assert result["saturation_fraction"] == 0.5
    assert result["peak_Nm"] == 1
    assert result["joint_rmse_rad"] == pytest.approx(0.1)
    assert result["saturation_by_axis"] == [0.25] * 3 + [0] * 4
    with pytest.raises(ValueError, match="saturation mismatch"):
        study.check_match(obs, {**obs, "tau_requested": req + 1e-13}, ("tau", "tau_requested"))


def test_public_synthetic_plant_closed_loop(tmp_path, monkeypatch):
    # Local synthetic input only. No registered observations or scorer files required.
    monkeypatch.setattr(study.loop, "CASES", ("example",))
    urdf = g1_model.prepare()
    mass, drag = 0.14, 0.08
    plant = excitation.with_payload(urdf, mass)
    obs = pid_trial.simulate(plant, urdf, drag, *pid_dataset.reference("medium"), study.DT)
    buffer = io.BytesIO()
    np.savez(buffer, **obs)
    report = {"timing_ms": {}, "pid_replay": {}, "equivalence": {}, "trials": []}
    study.compare(urdf, {"example": (mass, drag)}, {"example": mass},
                  {"validation/example/medium.npz": buffer.getvalue()}, tmp_path, report)
    assert len(report["trials"]) == len(report["timing_ms"]) == 10
    for errors in (*report["equivalence"].values(), *report["pid_replay"].values()):
        assert max(errors.values()) == 0
    static = report["summary"]["static"]
    assert static["mit_identified"]["joint_rmse_rad"] < 1e-12
    assert static["mit_nominal"]["joint_rmse_rad"] > 1e-3
    assert static["mit_zero"] == static["pid_pd"]
    with np.load(tmp_path / "medium-example-mit_identified.npz") as trial:
        matrix, y = excitation.regression(urdf, trial)
        np.testing.assert_allclose(matrix @ [mass, drag], y, atol=1e-6, rtol=0)


@pytest.mark.parametrize("corruption", ["train", "truth", "missing", "negative"])
def test_wrong_plant_rejected(tmp_path, corruption):
    spec = {"id": "test", "train": "a", "validation": "b"}
    folder = tmp_path / "scoring/test"
    folder.mkdir(parents=True)
    cases = {key: {"mass_kg": 0, "viscosity_Nms": 0} for key in study.loop.CASES}
    if corruption == "missing":
        del cases["case_0"]
    if corruption == "negative":
        cases["case_1"]["viscosity_Nms"] = -0.1
    raw = json.dumps({"cases": cases}).encode()
    hashes = {"urdf": sha256(b"model").hexdigest(), "train/index.json": "a",
              "validation/index.json": "b", "truth.json": sha256(raw).hexdigest()}
    if corruption == "train":
        hashes["train/index.json"] = "other"
    manifest = {"id": "test", "reason": "completed", "sha256": hashes}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "truth.json").write_bytes(raw if corruption != "truth" else b"changed")
    with pytest.raises(ValueError):
        study.plant_cases(tmp_path, spec, b"model")
