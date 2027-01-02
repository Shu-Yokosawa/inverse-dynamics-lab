import json
import sys

import numpy as np
import pytest

import log_acceleration as acc
import log_intake
from acceleration_study import session
from log_intake_study import example, write_example
from trial_record import digest


def intake(tmp_path, meta, rows):
    raw = tmp_path / "raw"
    write_example(raw, meta, rows)
    return log_intake.save(raw, tmp_path)


def test_round_trip(tmp_path):
    meta, rows, _ = session(98, True, 36)
    src, original = intake(tmp_path, meta, rows)
    hashes = {p.name: digest(p) for p in src.iterdir()}
    out, report = acc.save(src, tmp_path)
    assert hashes == {p.name: digest(p) for p in src.iterdir()}
    assert report["source"]["report_sha256"] == hashes["report.json"]
    for k in ("input_sha256", "transform_sha256", "observations_sha256"):
        assert report["source"][k] == original[k]
    assert report["units"] == {**original["units"], "ddq": "rad/s^2"}
    assert report["accepted_ranges"] == report["valid_ranges"] == [[5, 31]]
    assert report["excluded"] == {"edge": [[0, 5], [31, 36]]}
    assert report["acceleration_sha256"] == digest(out / "acceleration.npz")
    assert report == json.loads((out / "report.json").read_text())
    assert out.stat().st_mode & 0o077 == 0
    with np.load(src / "observations.npz") as raw, np.load(out / "acceleration.npz") as data:
        for k in raw.files:
            np.testing.assert_array_equal(raw[k], data[k])
        assert np.isfinite(data["ddq"][data["accepted"]]).all()
        assert np.isnan(data["ddq"][~data["valid"]]).all()


@pytest.mark.parametrize("column,value,key", [
    (2, "10", "position_limit"), (29, "50", "velocity_limit"),
    (30, "", "missing_tau"), (25, "", "missing_dq"),
    (43, "7", "tau_limit"), (57, "-7", "torque_command_limit"),
])
def test_one_bad_axis(tmp_path, column, value, key):
    meta, rows, _ = session(42, False, 41)
    rows[21][column] = value
    src, _ = intake(tmp_path, meta, rows)
    out, report = acc.save(src, tmp_path)
    assert report["excluded"][key] == [[20, 21]]
    assert report["valid_ranges"] == [[5, 15], [26, 36]]
    assert not report["identification_candidate"] and not report["accepted_ranges"]
    with np.load(out / "acceleration.npz") as data:
        assert not data["accepted"].any()
        assert np.isnan(data["ddq"][15:26]).all()


def test_no_dq_no_tau(tmp_path):
    meta, rows, _ = example(("q",))
    src, _ = intake(tmp_path, meta, rows)
    _, report = acc.save(src, tmp_path)
    assert not report["valid_count"]
    assert report["excluded"] == {"missing_dq": [[0, 8]], "missing_tau": [[0, 8]]}


def test_multiple_boundaries(tmp_path):
    meta, rows, _ = session(42, False, 50)
    for i, row in enumerate(rows[1:]):
        shift = 2000000 * (i >= 17) + 300000 * (i >= 23)
        for col in (0, 1):
            row[col] = str(int(row[col]) + shift)
    src, _ = intake(tmp_path, meta, rows)
    _, report = acc.save(src, tmp_path)
    assert report["split_before"] == [17, 23]
    assert report["excluded"]["short"] == [[17, 23]]
    assert report["valid_ranges"] == [[5, 12], [28, 45]]
    assert not report["accepted_count"]


@pytest.mark.parametrize("change", ["npz", "transform", "units", "candidate", "names"])
def test_inconsistent_artifacts(tmp_path, change, monkeypatch, capsys):
    meta, rows, _ = session(44, False, 25)
    rows[7][16] = ""
    src, report = intake(tmp_path, meta, rows)
    file = src / "observations.npz"
    if change == "npz":
        file.write_bytes(b"private")
    elif change == "transform":
        report["transform"]["schema"] = "private"
    elif change == "units":
        report["units"]["dq"] = "deg/s"
    elif change == "candidate":
        report["identification_candidate"] = True
    else:
        with np.load(file) as data:
            arrays = dict(data)
        arrays["names"] = arrays["names"][::-1]
        np.savez(file, **arrays)
        report["observations_sha256"] = digest(file)
    (src / "report.json").write_text(json.dumps(report))
    monkeypatch.setattr(sys, "argv", ["log_acceleration.py", str(src)])
    assert acc.main() == 1
    assert capsys.readouterr().err == "acceleration_processing_failed\n"


def test_preserve_hold(tmp_path):
    meta, rows, _ = session(42, False, 20)
    src, report = intake(tmp_path, meta, rows)
    report["identification_candidate"] = False
    (src / "report.json").write_text(json.dumps(report))
    _, saved = acc.save(src, tmp_path)
    assert saved["valid_count"] == 10
    assert not saved["accepted_count"] and not saved["identification_candidate"]
