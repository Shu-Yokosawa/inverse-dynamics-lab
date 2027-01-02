"""合成ログだけを使い、物理パラメータの同定に進めるかを考える3問。"""

import sys
import tempfile
from pathlib import Path

import acceleration_study
import calibration_check
import calibration_example
import log_intake
import log_intake_study


def _signals(root):
    print("\n問1　関節角・速度に加え、電流とトルク指令があれば、関節トルクは測れた？")
    meta, rows, _ = log_intake_study.example(("q", "dq", "motor_current", "torque_command"))
    folder = root / "signals"
    log_intake_study.write_example(folder, meta, rows)
    report, arrays = log_intake.inspect(folder)
    if ("tau" in arrays or report["missing_for_identification"] != ["tau"]
            or report["identification_candidate"]):
        raise ValueError("unexpected_intake")
    print("判定　校正済みの関節トルク（tau）なし。同定は保留です。")
    print("電流はモータの電気信号、指令は出したいトルクです。関節センサの有無と校正記録を確認しましょう。")


def _clock(root):
    print("\n問2　時計のずれを補正できたら、実機の同定に進める？")
    session, evidence = calibration_example.write_fixture(root / "clock", *calibration_example.fixture())
    report = calibration_check.inspect(session, evidence)
    clock = report["metrics"]["clock_ns"]
    if (clock["count"] != 8 or clock["after"]["max_abs"] != 0
            or report["status"] != "hold" or "independent_review_required" not in report["holds"]):
        raise ValueError("unexpected_calibration")
    print(f"判定　基準{clock['count']}点の時計の最大誤差は {clock['before']['max_abs']:.0f} ns"
          f" → {clock['after']['max_abs']:.0f} ns。実機への適用は保留（{report['status']}）です。")
    print("一致したのは合成データの基準点です。実機では別の記録で時計・関節角・トルクの校正を確認しましょう。")


def _gap(root):
    print("\n問3　41点の真ん中で1軸のトルクが抜けると、何点使える？")
    meta, rows, _ = acceleration_study.session(42, False, 41)
    clean, _ = acceleration_study.pipeline(root, meta, rows)
    column = rows[0].index("joint_torque:" + meta["joints"][0]["name"])
    rows[1 + 20][column] = ""  # ヘッダを除いた0始まりの20番目。
    gap, _ = acceleration_study.pipeline(root, meta, rows)
    if (clean["valid_count"] != 31 or clean["accepted_count"] != 31
            or gap["excluded"].get("missing_tau") != [[20, 21]]
            or gap["valid_count"] != 20 or gap["accepted_count"] != 0):
        raise ValueError("unexpected_gap")
    print(f"欠測なし　加速度が有効な点は{clean['valid_count']}点、同定候補は{clean['accepted_count']}点。")
    print(f"欠測あり　加速度が有効な点は{gap['valid_count']}点、同定候補は{gap['accepted_count']}点。")
    print("加速度の計算には前後5点ずつ必要です。欠測で前後20点ずつに分かれ、各10点が残ります。")
    print("今回は欠測の警告で記録全体の同定を保留します。まず欠測した時刻と軸を確認しましょう。")


def main():
    print("合成ログで学ぶ3問。各問の判定を読む前に、答えを予想してみましょう。")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _signals(root)
            _clock(root)
            _gap(root)
    except (OSError, ValueError, KeyError, RuntimeError):
        print("合成ログの判定を確認できなかったため、練習を中止しました。", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
