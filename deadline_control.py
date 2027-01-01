"""Event-time model of a synchronous MPC sender and a receiver with pre-staged PD."""

from dataclasses import dataclass

import numpy as np


PERIOD = 2_000_000
CUTOFF = 1_800_000
MODES = ("sync", "staged")


@dataclass(frozen=True)
class Costs:
    """Stage durations in nanoseconds. Handoffs use independent delivery channels."""

    observation: int = 50_000
    pd: int = 100_000
    planning: int = 300_000
    check: int = 50_000
    send_mpc: int = 100_000
    send_pd: int = 100_000

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in vars(self).values()):
            raise ValueError("expected nonnegative integer nanoseconds")


@dataclass(frozen=True)
class Packet:
    step: int
    kind: str
    arrival: int
    torque: np.ndarray


class Receiver:
    """Consume arrivals through the current deadline and expire missed generations."""

    def __init__(self):
        self.pending = []
        self.consecutive = 0
        self.step = 0

    def select(self, packets):
        if self.consecutive >= 3:
            raise RuntimeError("receiver stopped")
        start = self.step * PERIOD
        end = start + PERIOD
        self.pending.extend(packets)
        ready = [p for p in self.pending if p.arrival <= end]
        self.pending = [p for p in self.pending if p.arrival > end]
        current = {p.kind: p for p in ready if p.step == self.step and p.arrival >= start}
        discarded = len(ready) - len(current)
        packet = current.get("mpc") or current.get("pd")
        self.consecutive = 0 if "mpc" in current else self.consecutive + 1
        self.step += 1
        if self.consecutive == 3:
            return "stop", None, discarded
        if packet is None:
            return "hold", None, discarded
        return packet.kind, packet, discarded


class Timeline:
    """Advance one fixed release at a time. A late solve consumes the next CPU budget."""

    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError("unknown deadline policy")
        self.mode = mode
        self.receiver = Receiver()
        self.free_ns = 0

    def dispatch(self, costs, mpc, pd, previous):
        step = self.receiver.step
        release = step * PERIOD
        observed = max(release, self.free_ns) + costs.observation
        staged = self.mode == "staged"
        plan_start = observed + (costs.pd if staged else 0)
        checked = plan_start + costs.planning + costs.check
        cutoff = release + CUTOFF if staged else observed + PERIOD
        send = mpc is not None and checked <= cutoff
        self.free_ns = checked
        packets = []
        if staged or not send:
            if not staged:
                self.free_ns += costs.pd
            pd_ready = plan_start if staged else self.free_ns
            packets.append(Packet(step, "pd", pd_ready + costs.send_pd, pd))
        if send:
            packets.append(Packet(step, "mpc", checked + costs.send_mpc, mpc))
        kind, packet, discarded = self.receiver.select(packets)
        # PD is armed at the receiver and committed only when the deadline expires.
        delay = packet.arrival - release if kind == "mpc" else PERIOD
        if packet is not None and (packet.step != step or not 0 <= delay <= PERIOD):
            raise ValueError("stale command selected")
        record = dict(release_ns=release, observed_ns=observed, plan_start_ns=plan_start,
                      solved_ns=plan_start + costs.planning, checked_ns=checked,
                      cutoff_ns=cutoff, discarded=discarded,
                      applied_ns=-1 if packet is None else release + delay,
                      mpc_arrival_ns=-1, pd_arrival_ns=-1, kind=kind, delay_ns=delay,
                      selected_step=-1 if packet is None else packet.step)
        for sent in packets:
            record[sent.kind + "_arrival_ns"] = sent.arrival
        return (previous if packet is None else packet.torque), record
