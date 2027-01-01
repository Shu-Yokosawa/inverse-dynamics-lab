# G1 右腕の MIT モードと重力補償

静止姿勢を保つ場合と周期運動に追従する場合で、重力補償の効果を測る。仮想実機は [M1 の PID 試験](pid-dataset.md) と共通。検証用の目標を使って各制御器がその都度トルクを決める閉ループ試験である。[記録したトルクをそのまま入力する再生試験](m1-evaluation.md) とは評価対象が異なる。

## 5要素の指令

[MitCommand](../mit_control.py) に肩から手首の軸順で7要素ずつ渡す。単位は目標角が rad、目標角速度が rad/s、Kp が N·m/rad、Kd が N·m·s/rad、フィードフォワードと関節側の制限が N·m。

```python
from mit_control import MitCommand

command = MitCommand(q_ref, dq_ref, kp, kd, tau_ff)
requested, applied = command.torque(q, dq, effort)
```

要求値は `kp * (q_ref - q) + kd * (dq_ref - dq) + tau_ff`。合計した後に各軸の ±effort で制限する。対象はシミュレーションでの関節側の演算に限る。実機の通信、量子化、内部補償や電流ループは含まない。

## 実行環境

```bash
uv sync --locked
uv run --locked python -m pytest -q tests/test_mit_control.py tests/test_control_study.py
uv run --locked python control_study.py standard
uv run --locked python control_study.py small
```

テストは合成入力で動く。後半の2コマンドは採点側で実行する。[登録したデータ](../experiments/loop-lock.json) の各 ID について、Git 管理外の `runs/<id>/{train,validation}/` と、採点側の `scoring/<id>/manifest.json`、`truth.json` が必要。新しいクローンだけでは同じ仮想実機を再現できない。

1. [比較ランナー](../control_study.py) が固定したコード・モデル・入力を照合し、[訓練専用の別プロセス](experiment-loop.md) で低速・高速の両軌道から推定値を確定する。無雑音で加速度を含む M1 の理想観測を使用する。
2. 採点側で同じ生成回の分割、モデルと仮想実機のハッシュを照合し、4ケースの仮想実機を構成する。真値ファイルや最終評価の観測を推定器・制御器に渡さない。制御器は信頼済みのコードとしてシミュレータ内で動き、引数から観測、目標、参照モデル、周期と制限を受け取る。OS による制御器の隔離は行わない。
3. 各ケースを静止 `static` と周期運動 `medium` で評価する。先頭の目標角から初速ゼロで開始。2 ms 刻み、2.5秒間、[共通の Kp と Kd](../pid_trial.py)、URDF のトルク制限、観測と入力の遅延ゼロ、Euler 積分を使用する。仮想実機の肘に粘性抵抗を一度だけ加える。

| モード | 制御と補償 | 比較の目的 |
| --- | --- | --- |
| `pid` | 積分あり、公称重力 | 元の PID で medium の既存観測を再現 |
| `pid_pd` | Ki がゼロ、重力補償なし | MIT の等価性検査の基準 |
| `mit_zero` | フィードフォワードがゼロ | 比較用 PID と要求・適用トルク、角度、速度、飽和の一致を確認 |
| `mit_nominal` | 公称重力 | 補償ゼロと比較して重力補償の効果を測る |
| `mit_identified` | 同定重力 | 公称補償と比較して参照モデルの効果を測る |

重力は毎周期、観測角を独立した参照モデルに設定し、角速度ゼロのバイアストルクから求める。同定重力では推定した手先の追加質量だけを反映し、粘性のフィードフォワードは加えない。推定質量ゼロのケースでは公称補償との一致も検査する。

## 結果の確認

出力は所有者用の `scoring/control-<id>/report.json`。40試行が完了すると終了コード0になる。数値照合の絶対許容差は各 SI 単位で 1e-10。入力不一致、等価性違反、関節位置・速度超過、接触、計算異常、120秒の制限超過は試験を停止し、未完了として扱う。

- `summary` は各試行の全1,250点・7軸の関節角 RMSE を4ケースで等重み平均する。手先位置は距離、姿勢は相対回転角の RMS。周期運動の先頭0.5秒の姿勢保持も含む。
- ピークは全ケース・全軸・全時刻の飽和後の駆動トルクの絶対最大値。飽和時間率は、1軸でも要求値が制限を超えた時刻数を全時刻数で割った値。肘の受動抵抗は駆動トルクに含めない。
- `trials` にケース別の指標と NPZ のハッシュ、`equivalence` と `pid_replay` に照合差を記録する。時系列は同じディレクトリの NPZ に残す。`results_sha256` は再現照合に使える。実時間に依存する制御計算の所要時間は別の `timing_ms` と `*-clock.npy` に残す。

実験条件、独立レビュー、条件別の採否は [Issue #8](https://github.com/Shu-Yokosawa/inverse-dynamics-lab/issues/8) で管理する。
