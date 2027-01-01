import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pinocchio as pin
import pytest

import g1_model
import mpc_qp as qp


URDF = g1_model.prepare()
DT = 0.002
EFFORT = np.array([25, 25, 25, 25, 25, 5, 5])


def stationary(urdf=URDF, effort=EFFORT, angle=0.0):
    q = np.zeros((6, 7))
    q[:, 0] = angle
    return qp.Planner(urdf, DT, effort, q, q * 0, q * 0)


def test_stationary_gravity_and_previous_input(monkeypatch):
    planner = stationary(angle=0.2)
    q = planner.x[0, :7]
    dynamic = pin.buildModelFromXML(URDF.decode())
    gravity = pin.computeGeneralizedGravity(dynamic, dynamic.createData(), q)
    monkeypatch.setattr(qp, "_constrained", lambda *_: pytest.fail("unexpected constrained QP"))
    command = planner.solve(0, q, np.zeros(7), None)
    np.testing.assert_allclose(command, gravity, atol=1e-9, rtol=0)
    disturbed = planner.solve(1, q, np.zeros(7), gravity + 1)
    assert np.linalg.norm(disturbed - command) > 1e-6


def test_condensed_prediction_matches_local_euler_and_terminal_padding():
    q = np.linspace(-0.15, 0.3, 21).reshape(3, 7)
    dq, ddq = q * 2, q * -5
    planner = qp.Planner(URDF, DT, EFFORT, q, dq, ddq)
    np.testing.assert_array_equal(planner.x[3:], np.tile(np.r_[q[0], np.zeros(7)], (5, 1)))
    model = pin.buildModelFromXML(URDF.decode())
    data = model.createData()
    step = 2
    state = planner.x[step].copy()
    offset, gain = planner._prediction(step, state)
    torques = planner.u[step:].copy()
    torques[0] += 1e-7
    expected = []
    for k, torque in enumerate(torques, start=step):
        target = planner.x[k]
        pos, vel = target[:7], target[7:]
        acc = pin.aba(model, data, pos, vel, planner.u[k]).copy()
        fq, fv, fu = pin.computeABADerivatives(model, data, pos, vel, planner.u[k])
        acc += fq @ (state[:7] - pos) + fv @ (state[7:] - vel) + fu @ (torque - planner.u[k])
        next_velocity = state[7:] + DT * acc
        state = np.r_[state[:7] + DT * next_velocity, next_velocity]
        expected.append(state)
    np.testing.assert_allclose(offset + gain @ torques.ravel(), np.ravel(expected), atol=1e-11)
    assert np.isfinite(planner.solve(step, q[step], dq[step], None)).all()


def test_box_active_set_agrees_with_full_qp(monkeypatch):
    planner = stationary(effort=np.full(7, 5))
    q = np.zeros(7)
    q[0] = 0.01
    command = planner.solve(1, q, np.zeros(7), planner.u[0])
    assert np.abs(command).max() == pytest.approx(5.0)
    monkeypatch.setattr(qp, "_box_solution", lambda *_: None)
    complete = planner.solve(1, q, np.zeros(7), planner.u[0])
    np.testing.assert_allclose(command, complete, atol=1e-7, rtol=0)


@pytest.mark.parametrize("kind,limit,index", [("velocity", 1e-3, 7), ("upper", 3e-6, 0)])
def test_every_predicted_stage_respects_state_constraints(monkeypatch, kind, limit, index):
    root = ET.fromstring(URDF)
    root.find("joint[@type='revolute']/limit").set(kind, str(limit))
    planner = stationary(ET.tostring(root), angle=1e-4)
    original = qp._constrained
    plans = []

    def inspect(*args):
        plan = original(*args)
        plans.append(plan)
        return plan

    monkeypatch.setattr(qp, "_constrained", inspect)
    command = planner.solve(0, np.zeros(7), np.zeros(7), None)
    offset, gain = planner._prediction(0, np.zeros(14))
    states = (offset + gain @ plans[0]).reshape(5, 14)
    np.testing.assert_allclose(command, plans[0][:7], atol=1e-10)
    assert np.all(states[:, index] <= limit + 1e-10)
    assert states[-1, index] == pytest.approx(limit, abs=1e-10)


def test_infeasible_state_and_solver_failure(monkeypatch):
    planner = stationary(effort=np.full(7, 5))
    q, dq = np.zeros(7), np.zeros(7)
    q[0], dq[0] = planner.upper[35] - 1e-6, 20
    with pytest.raises(qp.SolveError):
        planner.solve(0, q, dq, None)
    monkeypatch.setattr(qp, "minimize", lambda *a, **k: SimpleNamespace(success=False, message="limit"))
    with pytest.raises(qp.SolveError, match="limit"):
        planner.solve(0, q, dq, None)


def test_reject_bad_last_stage_even_with_valid_first_torque(monkeypatch):
    planner = stationary(effort=np.full(7, 5))
    monkeypatch.setattr(qp, "_box_solution", lambda *_: np.r_[np.zeros(34), 6.0])
    with pytest.raises(qp.SolveError, match="torque"):
        planner.solve(0, np.full(7, 0.01), np.zeros(7), None)
