"""G1 right arm with an integer-nanosecond command switch inside each 2 ms cycle."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


PERIOD_NS = 2_000_000
_NS_PER_SECOND = 1_000_000_000


def _vector(values, name):
    array = np.asarray(values)
    if array.shape != (7,) or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
        raise ValueError(f"expected seven finite values for {name}")
    return array.astype(float, copy=False)


class Plant:
    def __init__(self, urdf: bytes, initial_q):
        self.model = model = mj.MjModel.from_xml_string(urdf.decode())
        names = [model.joint(i).name for i in range(model.njnt)]
        if (not (model.nq == model.nv == len(names) == 7)
                or names[3] != "right_elbow_joint" or not model.jnt_limited.all()
                or np.any(model.jnt_type != mj.mjtJoint.mjJNT_HINGE)):
            raise ValueError("expected a fixed-base seven-axis G1 right arm")
        root = ET.fromstring(urdf)
        limits = [root.find(f"joint[@name='{name}']/limit") for name in names]
        self.velocity = np.array([float(x.get("velocity", "nan")) for x in limits])
        self.effort = np.array([float(x.get("effort", "nan")) for x in limits])
        self.lower, self.upper = model.jnt_range.T
        if (not np.isfinite([self.lower, self.upper, self.velocity, self.effort]).all()
                or np.any(self.lower >= self.upper) or np.any(self.velocity <= 0)
                or np.any(self.effort <= 0)):
            raise ValueError("invalid joint limits")
        model.opt.integrator = mj.mjtIntegrator.mjINT_EULER
        model.opt.timestep = PERIOD_NS / _NS_PER_SECOND
        self.time_ns = 0
        self.data = mj.MjData(model)
        self.data.qpos[:] = _vector(initial_q, "initial_q")
        self._check_state()

    def observe(self):
        return self.data.qpos.copy(), self.data.qvel.copy()

    def _check_state(self):
        data = self.data
        if data.warning.number.any() or not np.isfinite([data.qpos, data.qvel, data.qacc]).all():
            raise ValueError("MuJoCo warning or nonfinite state")
        if np.any(data.qpos < self.lower) or np.any(data.qpos > self.upper):
            raise ValueError("joint position limit exceeded")
        if np.any(np.abs(data.qvel) > self.velocity):
            raise ValueError("joint velocity limit exceeded")
        if data.nefc or data.ncon:
            raise ValueError("unexpected constraint or contact")

    def advance(self, previous, current, delay_ns):
        """Hold previous for delay_ns, then current for the rest of this cycle."""
        if (not isinstance(delay_ns, (int, np.integer)) or isinstance(delay_ns, bool)
                or not 0 <= delay_ns <= PERIOD_NS):
            raise ValueError("delay_ns must be an integer in [0, 2000000]")
        delay_ns = int(delay_ns)
        previous = _vector(previous, "previous torque")
        current = _vector(current, "current torque")
        if np.any(np.abs(previous) > self.effort) or np.any(np.abs(current) > self.effort):
            raise ValueError("joint effort limit exceeded")

        for duration, torque in ((delay_ns, previous), (PERIOD_NS - delay_ns, current)):
            if not duration:
                continue
            self.model.opt.timestep = duration / _NS_PER_SECOND
            mj.mj_step1(self.model, self.data)
            if self.data.nefc or self.data.ncon or self.data.warning.number.any():
                raise ValueError("constraint, contact or warning before integration")
            self.data.qfrc_applied[:] = torque
            mj.mj_step2(self.model, self.data)
            if self.model.ngeom:
                mj.mj_fwdPosition(self.model, self.data)
            self._check_state()
            # Convert the absolute integer clock, not a running sum of floats.
            self.time_ns += duration
            self.data.time = self.time_ns / _NS_PER_SECOND
