import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import pinocchio as pin
import pytest

import bimanual_model
import bimanual_trial as trial
import openarm_model
import pid_trial


OPENARM = openarm_model.prepare()
FRAMES = ("openarm_left_hand_tcp", "openarm_right_hand_tcp")
OPTIONS = dict(names=openarm_model.NAMES, kp=[20, 18, 15, 10, 2, 1, 1],
               kd=[1, 1, 0.7, 0.5, 0.04, 0.02, 0.02])


def targets(n=8):
    q = np.zeros((n, 14))
    q[:, [1, 8]] = [-0.2, 0.2]
    q[:, [3, 10]] = 0.4
    return q, np.zeros_like(q), np.zeros_like(q)


def test_g1_defaults_and_explicit_options_agree():
    nominal = bimanual_model.prepare()
    masses = [0.03, 0.07]
    default = trial.loaded(nominal, masses)
    explicit = trial.loaded(nominal, masses, frames=("left_rubber_hand", "right_rubber_hand"),
                            offset=[0.08, 0, 0])
    assert default == explicit
    old = trial.simulate(default, nominal, targets())
    new = trial.simulate(explicit, nominal, targets(), names=bimanual_model.names(),
                         kp=pid_trial.KP, kd=pid_trial.KD)
    assert old.keys() == new.keys() == {"time", "q", "dq", "ddq", "tau", "tau_requested", "names"}
    for key in old:
        np.testing.assert_array_equal(old[key], new[key])


def test_openarm_tcp_mounts_and_static_gravity_balance():
    loaded = trial.loaded(OPENARM, [0.03, 0.07], frames=FRAMES, offset=[0, 0, 0])
    root = ET.fromstring(loaded)
    for side, frame in zip(trial.SIDES, FRAMES):
        joint = root.find(f"joint[@name='{side}_payload_mount']")
        assert joint.find("parent").get("link") == frame
        assert joint.find("origin").get("xyz") == "0 0 0"
    ref = targets()
    obs = trial.simulate(loaded, loaded, ref, **OPTIONS)
    np.testing.assert_array_equal(obs["names"], openarm_model.NAMES)
    np.testing.assert_allclose(obs["q"], ref[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(obs["dq"], 0, atol=1e-12)
    model = pin.buildModelFromXML(loaded.decode())
    command = trial.controller(loaded, ref, model.effortLimit, **OPTIONS)
    requested, applied = command(0, ref[0][0] - 0.01, ref[1][0] + 0.05)
    delta = 0.01 * np.tile(OPTIONS["kp"], 2) - 0.05 * np.tile(OPTIONS["kd"], 2)
    np.testing.assert_allclose(requested - obs["tau_requested"][0], delta, atol=1e-12)
    np.testing.assert_array_equal(applied, np.clip(requested, -model.effortLimit, model.effortLimit))


def test_reject_reordered_frames_axes_and_bad_inputs():
    with pytest.raises(ValueError, match="frames"):
        trial.loaded(OPENARM, [0.1, 0], frames=FRAMES[::-1])
    with pytest.raises(ValueError, match="offset"):
        trial.loaded(OPENARM, [0.1, 0], frames=FRAMES, offset=[0, 0, np.nan])
    with pytest.raises(ValueError, match="order"):
        trial.simulate(OPENARM, OPENARM, targets(), names=openarm_model.NAMES[::-1])
    with pytest.raises(ValueError, match="controller joint order"):
        trial.controller(OPENARM, targets(), np.ones(14), names=bimanual_model.names())
    for bad in [dict(kp=np.ones(14)), dict(kd=[-1] * 7), dict(kd=[np.inf] * 7)]:
        with pytest.raises(ValueError):
            trial.simulate(OPENARM, OPENARM, targets(), **{**OPTIONS, **bad})


@pytest.mark.parametrize("fault", ["position", "velocity", "effort", "warning", "contact"])
def test_terminal_fault_is_rejected(monkeypatch, fault):
    advance = mj.mj_step2
    calls = 0

    def inject(model, data):
        nonlocal calls
        advance(model, data)
        calls += 1
        if calls == 2:
            if fault == "position":
                data.qpos[0] = model.jnt_range[0, 1] + 0.1
            elif fault == "velocity":
                data.qvel[0] = 50
            elif fault == "effort":
                data.qfrc_applied[0] = 50
            elif fault == "warning":
                data.warning.number[0] = 1
            else:
                data.ncon = 1

    monkeypatch.setattr(mj, "mj_step2", inject)
    with pytest.raises(ValueError, match="state|torque"):
        trial.simulate(OPENARM, OPENARM, targets(2), **OPTIONS)
    assert calls == 2
