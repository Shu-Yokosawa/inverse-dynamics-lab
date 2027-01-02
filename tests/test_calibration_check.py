import json
import sys
from copy import deepcopy

import pytest

import calibration_check as check
from calibration_example import fixture, write_fixture
from trial_record import digest


def test_paired_errors_and_provenance(tmp_path):
    src, evidence = write_fixture(tmp_path, *fixture())
    hashes = {p.name: digest(p) for folder in (src, evidence) for p in folder.iterdir()}
    out, report = check.save(src, evidence, tmp_path)
    assert out.stat().st_mode & 0o077 == 0
    assert report == json.loads((out / "report.json").read_text())
    assert report == check.inspect(src, evidence)
    assert hashes == report["input_sha256"] | report["evidence_sha256"]
    assert hashes == {p.name: digest(p) for folder in (src, evidence) for p in folder.iterdir()}
    assert report["intake_candidate"] and not report["identification_candidate"]
    assert report["holds"] == ["independent_review_required"] and report["status"] == "hold"
    assert report["matched_points"] == 8 and report["sample_range"] == [0, 8]
    assert not report["excluded"] and not report["without_comparison"] and not report["worse_rmse"]
    assert len(report["metrics"]) == 29
    for k, item in report["metrics"].items():
        assert item["count"] == 8
        assert item["after"]["max_abs"] <= (1 if k == "clock_ns" else 1e-10)
    assert report["metrics"]["clock_ns"]["before"]["bias"] == -50011.5
    assert report["metrics"]["clock_ns"]["after"]["max_abs"] == 0
    assert report["metrics"]["q_rad/openarm_left_joint2"]["before"]["bias"] == pytest.approx(-.02)
    assert report["metrics"]["tau_Nm/openarm_left_joint1"]["before"]["max_abs"] > .1


def test_fixed_correspondence_and_coverage(tmp_path):
    meta, rows, record, refs = fixture()
    pts = refs["points"]
    record["valid_ns"] = [pts[1]["time_ns"], pts[-1]["time_ns"]]
    pts[2]["time_ns"] += 1
    rows[4][30] = ""
    del pts[4]["q_rad"]
    result = check.inspect(*write_fixture(tmp_path, meta, rows, record, refs))
    assert result["sample_range"] == [1, 7]
    assert result["matched_points"] == 5
    assert result["excluded"] == {"outside_validity": 2, "no_exact_sample": 1, "missing_tau": 1}
    assert result["metrics"]["tau_Nm/openarm_left_joint1"]["count"] == 4
    assert result["metrics"]["q_rad/openarm_left_joint1"]["count"] == 4
    assert result["metrics"]["clock_ns"]["count"] == 5
    assert "intake_hold" in result["holds"]


def test_worse_and_unverified_are_visible(tmp_path):
    meta, rows, record, refs = fixture()
    meta["clock"]["synchronized"] = False
    record["clock_correction"]["offset_ns"] = 150000
    for p in refs["points"]:
        p["q_rad"]["openarm_right_joint7"] -= .14
    result = check.inspect(*write_fixture(tmp_path, meta, rows, record, refs))
    assert set(result["worse_rmse"]) == {"clock_ns", "q_rad/openarm_right_joint7"}
    assert result["warnings"] == ["sync_unverified"]
    assert not result["identification_candidate"] and "intake_hold" in result["holds"]


def test_missing_evidence(tmp_path):
    src, _ = write_fixture(tmp_path, *fixture())
    result = check.inspect(src, tmp_path)
    assert "metrics" not in result and result["status"] == "hold"
    assert {"missing_calibration.json", "missing_references.json"} <= set(result["holds"])


def test_missing_corrections_are_not_imputed(tmp_path):
    meta, rows, record, refs = fixture()
    del meta["signals"]["joint_torque"]["calibration"]
    record["clock_correction"] = None
    result = check.inspect(*write_fixture(tmp_path, meta, rows, record, refs))
    assert result["excluded"] == {"missing_clock_correction": 8, "no_calibrated_torque": 112}
    assert len(result["without_comparison"]) == 15
    assert "incomplete_coverage" in result["holds"]
    assert not result["identification_candidate"]


def test_no_points(tmp_path):
    meta, rows, record, refs = fixture()
    refs["points"] = []
    result = check.inspect(*write_fixture(tmp_path, meta, rows, record, refs))
    assert "incomplete_coverage" in result["holds"]
    assert not result["metrics"] and not result["identification_candidate"]


@pytest.mark.parametrize("mismatch", ["session", "samples", "joint", "model", "source", "origin",
                                      "time", "ref", "clock", "kind", "record_hash", "reference_unit"])
def test_reject_inconsistent_evidence(tmp_path, mismatch, monkeypatch, capsys):
    meta, rows, record, refs = fixture()
    record = deepcopy(record)
    if mismatch == "session":
        record["calibration_session_id"] = meta["session_id"]
    elif mismatch == "joint":
        record["joints"].reverse()
    elif mismatch == "model":
        record["model_revision"] = "different"
    elif mismatch == "source":
        record["signals"]["joint_torque"]["source"] = "joint_command"
    elif mismatch == "origin":
        record["joints"][0]["zero_rad"] = 0.
    elif mismatch == "time":
        refs["points"][1]["time_ns"] = refs["points"][0]["time_ns"]
    elif mismatch == "ref":
        refs["points"][1]["reference_ns"] = refs["points"][0]["reference_ns"]
    elif mismatch == "clock":
        record["clock_id"] = "private"
    elif mismatch == "kind":
        refs["kind"] = "recorded"
    elif mismatch == "reference_unit":
        refs["points"][0]["q_deg"] = {}
    src, evidence = write_fixture(tmp_path, meta, rows, record, refs)
    if mismatch == "record_hash":
        with (evidence / "calibration.json").open("a") as stream:
            stream.write(" ")
    if mismatch == "samples":
        record["calibration_samples_sha256"] = digest(src / "samples.csv").upper()
        path = evidence / "calibration.json"
        path.write_text(json.dumps(record))
        path_refs = evidence / "references.json"
        refs = json.loads(path_refs.read_text())
        refs["calibration_sha256"] = digest(path)
        path_refs.write_text(json.dumps(refs))
    monkeypatch.setattr(sys, "argv", ["calibration_check.py", str(src), str(evidence)])
    assert check.main() == 1
    assert capsys.readouterr().err == "calibration_check_failed\n"
