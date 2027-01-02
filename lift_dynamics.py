"""Planar lift of a rigid bar with two endpoint masses and vertical supports."""

import math
from numbers import Real
from time import perf_counter_ns

import numpy as np


DT = 0.002
MASS = 0.40
G = 9.81
LIMIT = 4.0
PUSH_START = 425
PUSH_END = 465
STEPS = 1000


def _reference(t):
    """COM height and its first two derivatives, in SI units."""
    if t <= 0.25:
        return 0.0, 0.0, 0.0
    if t >= 1.45:
        return 0.12, 0.0, 0.0
    s = (t - 0.25) / 1.2
    return (0.12 * s**3 * (10 - 15 * s + 6 * s**2),
            0.12 / 1.2 * 30 * s**2 * (1 - s)**2,
            0.12 / 1.2**2 * 60 * s * (1 - s) * (1 - 2 * s))


def _control(t, z, v, theta, omega, fraction, inertia_per_span, mode):
    ref, speed, accel = _reference(t)
    total = MASS * (G + accel + 225 * (ref - z) + 26 * (speed - v))
    delta = -inertia_per_span * (225 * theta + 26 * omega) if mode == "coordinated" else 0.
    left = (1 - fraction) * total - delta
    right = fraction * total + delta
    return ref, (left, right), (min(max(left, 0.), LIMIT), min(max(right, 0.), LIMIT))


def simulate(span: float, fraction: float, disturbance: str, mode: str) -> dict[str, np.ndarray]:
    """Log states at grid points and forces over the following 2 ms intervals.

    Positive theta raises the right endpoint. Supports act up and 'down' acts down.
    """
    if any(not isinstance(x, Real) or isinstance(x, bool) or not math.isfinite(x)
           for x in (span, fraction)):
        raise ValueError("expected finite span and fraction")
    span, fraction = float(span), float(fraction)
    inertia = MASS * span * span * fraction * (1 - fraction)
    if span <= 0 or not 0 < fraction < 1 or not 0 < inertia < math.inf:
        raise ValueError("expected positive span and two positive endpoint masses")
    if disturbance not in ("none", "left", "right") or mode not in ("height", "coordinated"):
        raise ValueError("unknown disturbance or control mode")

    time = np.arange(STEPS + 1) * DT
    target, z, v, theta, omega = np.zeros((5, STEPS + 1))
    requested, applied, down = np.zeros((3, STEPS, 2))
    control_ns = np.empty(STEPS, dtype=np.int64)
    if disturbance != "none":
        down[PUSH_START:PUSH_END, 0 if disturbance == "left" else 1] = 0.30

    height = velocity = angle = rate = 0.0
    inertia_per_span = inertia / span
    for i in range(STEPS):
        start = perf_counter_ns()
        ref, command, support = _control(i * DT, height, velocity, angle, rate,
                                         fraction, inertia_per_span, mode)
        control_ns[i] = perf_counter_ns() - start
        target[i], requested[i], applied[i] = ref, command, support

        left = support[0] - float(down[i, 0])
        right = support[1] - float(down[i, 1])
        moment = span * math.cos(angle) * ((1 - fraction) * right - fraction * left)
        # Semi-implicit Euler uses the new velocities for both coordinate updates.
        velocity += DT * (left + right - MASS * G) / MASS
        rate += DT * moment / inertia
        height += DT * velocity
        angle += DT * rate
        z[i + 1], v[i + 1], theta[i + 1], omega[i + 1] = height, velocity, angle, rate

    target[-1] = _reference(time[-1])[0]
    result = dict(time=time, target=target, z=z, v=v, theta=theta, omega=omega,
                  requested=requested, applied=applied, down=down, control_ns=control_ns)
    if not all(np.isfinite(values).all() for values in result.values()):
        raise ValueError("nonfinite lift simulation")
    return result
