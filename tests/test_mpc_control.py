import mujoco as mj
import numpy as np
import pytest

import g1_model
import mit_control
import mpc_control
from mpc_study import DT, Injected


class Dummy:
    def __init__(self):
        self.previous = []

    def solve(self, step, q, dq, previous):
        self.previous.append(previous)
        return np.full(7, 0.1)


@pytest.fixture
def setup():
    model = mj.MjModel.from_xml_string(g1_model.prepare().decode())
    return model, np.full(7, 1.), (np.zeros(7), np.zeros(7), np.ones(7), np.zeros(7))


@pytest.mark.parametrize("failure", ["deadline", "solve_error", "invalid"])
def test_discard_failed_solution_then_recover(setup, failure):
    model, limits, inputs = setup
    solver = Dummy()
    injected = Injected(solver, {1: failure})
    guard = mpc_control.Controller(injected, model, DT, limits, clock=lambda: injected.now)
    np.testing.assert_array_equal(guard(*inputs)[1], np.full(7, 0.1))
    expected = mit_control.controller(model, DT, limits)(*inputs)
    np.testing.assert_array_equal(guard(*inputs), expected)
    assert np.max(np.abs(expected[1])) == 1.
    np.testing.assert_array_equal(guard(*inputs)[1], np.full(7, 0.1))
    np.testing.assert_array_equal(solver.previous[-1], expected[1])
    assert guard.events == [(1, failure)] and guard.consecutive == 0


def test_third_failure_stops_before_application(setup):
    model, limits, inputs = setup
    solver = Injected(Dummy(), {0: "invalid", 1: "deadline", 2: "solve_error"})
    guard = mpc_control.Controller(solver, model, DT, limits, clock=lambda: solver.now)
    guard(*inputs)
    guard(*inputs)
    with pytest.raises(mpc_control.TrialStop, match="step 2"):
        guard(*inputs)
    with pytest.raises(mpc_control.TrialStop):
        guard(*inputs)
    assert guard.step == 2


def test_exact_deadline_allowed_and_bad_measurement_aborts(setup):
    model, limits, inputs = setup
    ticks = iter([0, 2_000_000, 3_000_000])
    guard = mpc_control.Controller(Dummy(), model, DT, limits, clock=lambda: next(ticks))
    guard(*inputs)
    with pytest.raises(ValueError, match="nonfinite"):
        guard(np.full(7, np.nan), *inputs[1:])
    assert guard.step == 1 and not guard.events


@pytest.mark.parametrize("answer", [np.ones(6), np.full(7, 1.1), np.full(7, np.inf)])
def test_reject_malformed_or_out_of_range_command(setup, answer):
    model, limits, inputs = setup
    solver = Dummy()
    solver.solve = lambda *args: answer
    guard = mpc_control.Controller(solver, model, DT, limits)
    guard(*inputs)
    assert guard.events == [(0, "invalid")]
