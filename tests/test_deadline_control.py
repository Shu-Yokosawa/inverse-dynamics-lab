import numpy as np
import pytest

from deadline_control import CUTOFF, PERIOD, Costs, Packet, Receiver, Timeline


MPC = np.zeros(7)
PD = np.ones(7)
PREV = -PD


@pytest.mark.parametrize("planning,kind", [(1_600_000, "mpc"), (1_600_001, "pd")])
def test_checked_cutoff(planning, kind):
    applied, row = Timeline("staged").dispatch(Costs(planning=planning), MPC, PD, PREV)
    assert row["checked_ns"] == CUTOFF + planning - 1_600_000
    assert row["kind"] == kind
    assert row["delay_ns"] == (1_900_000 if kind == "mpc" else PERIOD)
    np.testing.assert_array_equal(applied, MPC if kind == "mpc" else PD)


@pytest.mark.parametrize("mode,handoff,late", [("sync", 1_600_000, "hold"), ("staged", 1_500_000, "pd")])
def test_deadline_and_one_ns_late(mode, handoff, late):
    timeline = Timeline(mode)
    _, row = timeline.dispatch(Costs(send_mpc=handoff), MPC, PD, PREV)
    assert row["applied_ns"] == PERIOD and row["kind"] == "mpc"
    _, row = timeline.dispatch(Costs(send_mpc=handoff + 1), MPC, PD, MPC)
    assert row["kind"] == late and row["mpc_arrival_ns"] == 2 * PERIOD + 1
    _, row = timeline.dispatch(Costs(), MPC, PD, PREV)
    assert row["discarded"] == 1 and row["selected_step"] == 2


def test_old_torque_never_reused_as_new_command():
    receiver = Receiver()
    receiver.select([Packet(0, "mpc", PERIOD + 1, MPC)])
    kind, packet, dropped = receiver.select([Packet(1, "pd", PERIOD + 10, PD)])
    assert (kind, packet.step, dropped) == ("pd", 1, 1)


def test_previous_solution_must_not_shift_next_release():
    timeline = Timeline("staged")
    _, row = timeline.dispatch(Costs(planning=2_100_000), MPC, PD, PREV)
    assert row["kind"] == "pd" and row["applied_ns"] == PERIOD
    _, next_row = timeline.dispatch(Costs(), MPC, PD, PD)
    assert next_row["release_ns"] == PERIOD
    assert next_row["observed_ns"] == row["checked_ns"] + 50_000
    assert next_row["cutoff_ns"] == PERIOD + CUTOFF


def test_unavailable_pd_holds_then_third_fault_stops():
    timeline = Timeline("staged")
    torque, row = timeline.dispatch(Costs(send_pd=PERIOD), None, PD, PREV)
    assert row["kind"] == "hold" and row["applied_ns"] == -1
    np.testing.assert_array_equal(torque, PREV)
    assert timeline.dispatch(Costs(), None, PD, PREV)[1]["kind"] == "pd"
    assert timeline.dispatch(Costs(), None, PD, PD)[1]["kind"] == "stop"
    with pytest.raises(RuntimeError, match="stopped"):
        timeline.dispatch(Costs(), MPC, PD, PD)


def test_sync_deadline_begins_after_observation():
    _, row = Timeline("sync").dispatch(Costs(planning=1_950_000), MPC, PD, PREV)
    assert row["checked_ns"] == row["cutoff_ns"]
    assert row["mpc_arrival_ns"] > PERIOD and row["kind"] == "hold"
    _, row = Timeline("sync").dispatch(Costs(planning=1_950_001), MPC, PD, PREV)
    assert row["mpc_arrival_ns"] == -1 and row["pd_arrival_ns"] > PERIOD
