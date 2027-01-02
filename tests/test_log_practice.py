import tempfile

import pytest

import log_practice as practice


def test_three_synthetic_questions_are_repeatable_and_leave_no_logs(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    outputs = []
    for _ in range(2):
        assert practice.main() == 0
        captured = capsys.readouterr()
        assert not captured.err
        outputs.append(captured.out)
        assert not list(tmp_path.iterdir())
    assert outputs[0] == outputs[1]
    text = outputs[0]
    assert text.index("問1") < text.index("（tau）なし") < text.index("問2")
    assert text.index("問2") < text.index("基準8点") < text.index("問3")
    assert "50022 ns → 0 ns" in text and "保留（hold）" in text
    assert "有効な点は31点、同定候補は31点" in text
    assert "有効な点は20点、同定候補は0点" in text
    for hidden in (str(tmp_path), "samples.csv", "1700000000000000000", "openarm_left_joint"):
        assert hidden not in text


@pytest.mark.parametrize("fault", ["unexpected_sensor", "review_skipped", "gap_ignored"])
def test_stop_if_decision_changes(fault, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    if fault == "unexpected_sensor":
        monkeypatch.setattr(practice.log_intake, "inspect", lambda _: ({}, {"tau": 1}))
    elif fault == "review_skipped":
        inspect = practice.calibration_check.inspect
        monkeypatch.setattr(practice.calibration_check, "inspect",
                            lambda *args: {**inspect(*args), "status": "passed"})
    else:
        pipeline = practice.acceleration_study.pipeline

        def accept_everything(*args):
            report, data = pipeline(*args)
            return {**report, "accepted_count": report["valid_count"]}, data

        monkeypatch.setattr(practice.acceleration_study, "pipeline", accept_everything)
    assert practice.main() != 0
    captured = capsys.readouterr()
    assert "中止" in captured.err
    assert str(tmp_path) not in captured.err + captured.out
    assert not list(tmp_path.iterdir())
