import numpy as np
import pytest

import deadline_study as study
import g1_model


def test_synthetic_trial_and_history_integrity(tmp_path):
    urdf = g1_model.prepare()
    zero = np.zeros((425, 7))
    effort = np.array([25, 25, 25, 25, 25, 5, 5])
    row = study.trial(tmp_path, "staged", "late", urdf, urdf, (zero, zero, zero), effort)
    assert (row["fallback_count"], row["misses"], row["discarded"]) == (1, 0, 1)
    assert study.loop.fingerprint(row)
    with np.load(tmp_path / "staged-late.npz") as f:
        trace = dict(f)
    trace["mpc_arrival_ns"][100] += study.PERIOD
    with pytest.raises(ValueError, match="invalid command delivery"):
        study.score(trace, zero)
    trace["mpc_arrival_ns"][100] -= study.PERIOD
    trace["previous"][2, 0] += 1.
    with pytest.raises(ValueError, match="broken torque"):
        study.score(trace, zero)


def test_measured_stops_and_regressions_cannot_pass():
    def make(mode, scenario):
        misses = int(mode == "sync")
        return dict(mode=mode, scenario=scenario, stopped=scenario == "stop", cycles=422,
                    motion_rmse_rad=1., misses=misses, miss_fraction=misses/422, fallback_fraction=0.)

    rows = [make(m, s) for m in study.MODES for s in study.SCENARIOS]
    timed = [make(m, f"measured_{i}") for m in study.MODES for i in range(3)]
    assert study.summarize(rows, timed)["measured_passed"]
    timed[-1].update(stopped=True, motion_rmse_rad=None)
    result = study.summarize(rows, timed)
    assert not result["measured_passed"] and result["synthetic_passed"]
    timed[-1].update(stopped=False, motion_rmse_rad=1.3)
    assert not study.summarize(rows, timed)["measured_passed"]
    with pytest.raises(ValueError, match="incomplete"):
        study.summarize(rows, timed[:-1])
