import json
import sys

import numpy as np
import pytest

import log_intake as intake
from log_intake_study import example, write_example
from trial_record import digest


def test_save(tmp_path):
    meta, rows, expected = example()
    meta["signals"] = dict(reversed(list(meta["signals"].items())))
    source = tmp_path / "session"
    write_example(source, meta, rows)
    before = {p.name: digest(p) for p in source.iterdir()}
    out, report = intake.save(source, tmp_path)
    assert report["identification_candidate"] and not report["warnings"]
    assert before == report["input_sha256"] == {p.name: digest(p) for p in source.iterdir()}
    assert report == json.loads((out / "report.json").read_text())
    assert digest(out / "observations.npz") == report["observations_sha256"]
    assert out.stat().st_mode & 0o077 == 0
    with np.load(out / "observations.npz", allow_pickle=False) as data:
        assert data["names"].tolist() == intake.model.NAMES
        for key, values in expected.items():
            np.testing.assert_allclose(data[key], values, atol=1e-10, rtol=0)
    meta["joints"][0]["direction"] *= -1
    write_example(tmp_path / "flipped", meta, rows)
    altered, arrays = intake.inspect(tmp_path / "flipped")
    assert altered["transform_sha256"] != report["transform_sha256"]
    np.testing.assert_allclose(arrays["q"][:, 0], -expected["q"][:, 0])


@pytest.mark.parametrize("signals", [("q",), ("q", "dq", "motor_current", "torque_command"),
                                     ("q", "dq", "joint_torque")])
def test_no_inferred_torque(tmp_path, signals):
    meta, rows, _ = example(signals)
    if "joint_torque" in signals:
        del meta["signals"]["joint_torque"]["calibration"]
    write_example(tmp_path / "source", meta, rows)
    report, arrays = intake.inspect(tmp_path / "source")
    assert not report["identification_candidate"]
    assert "tau" in report["missing_for_identification"] and "tau" not in arrays
    assert ("uncalibrated_torque" in arrays) == ("joint_torque" in signals)
    assert ("dq" in report["missing_for_identification"]) == ("dq" not in signals)


def test_gap_missing_limit(tmp_path):
    meta, rows, _ = example()
    del rows[3]
    rows[2][31] = ""
    rows[1][58] = "-40000"
    write_example(tmp_path / "gap", meta, rows)
    report, arrays = intake.inspect(tmp_path / "gap")
    assert arrays["segment"].tolist() == [0, 0, 1, 1, 1, 1, 1]
    assert np.isnan(arrays["tau"][1, 1])
    assert report["missing_by_axis"]["tau"] == [0, 1] + [0] * 12
    assert report["limits_by_axis"]["torque_command_limit"] == [1] + [0] * 13
    assert not report["identification_candidate"]


@pytest.mark.parametrize("path,value", [
    (("joints", 0, "name"), "openarm_right_joint1"),
    (("joints", 1, "direction"), True), (("joints", 3, "zero_rad"), float("inf")),
    (("signals", "dq", "unit"), "deg"), (("signals", "joint_torque", "source"), "motor_sensor"),
    (("signals", "joint_torque", "calibration", "scale", 2), 0),
    (("signals", "joint_torque", "calibration", "reference"), " "),
    (("signals", "joint_torque", "calibration", "bias_Nm"), [0]),
    (("signals", "torque_command", "calibration"), {}),
    (("model_revision",), "other"), (("session_id",), ""), (("clock", "synchronized"), 1),
])
def test_reject_metadata(path, value):
    meta, _, _ = example()
    field = meta
    for key in path[:-1]:
        field = field[key]
    field[path[-1]] = value
    with pytest.raises(ValueError):
        intake.validate(meta)


def test_reject_redacted(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "private"
    meta, rows, _ = example()
    rows[2][2] = "private"
    write_example(folder, meta, rows)
    monkeypatch.setattr(sys, "argv", ["log_intake.py", str(folder)])
    assert intake.main() == 1
    assert capsys.readouterr().err == "rejected invalid_number\n"
    (folder / "metadata.json").write_text('{"private":1,"private":2}')
    assert intake.main() == 1
    assert capsys.readouterr().err == "rejected duplicate_metadata_key\n"
    link = tmp_path / "symlink"
    link.symlink_to(folder)
    with pytest.raises(ValueError, match="unreadable_input"):
        intake.inspect(link)
