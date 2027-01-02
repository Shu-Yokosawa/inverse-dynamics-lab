# OpenArm v10 の保存ログを検査する

[同定手順](identification.md)の入口で、保存済みの1セッションをローカルで読み、14軸の観測と品質レポートを作る。機器への接続や駆動は行わない。

## 合成例で試す

リポジトリ直下で実行する。最初のコマンドが生成する2ファイルを入力形式の見本にできる。合成例の校正値を実機用に流用しない。

```bash
example_dir=$(uv run --locked python log_intake_study.py --example)
uv run --locked python log_intake.py "$example_dir"
uv run --locked python log_intake_study.py
```

2行目は保存先と判定の要約を表示する。3行目は毎回新しい合成入力だけを使い、単位変換の最大絶対誤差、異常検知、原本の保全、再読込の一致を検証する。
結果は `scoring/intake-*/report.json` に保存する。独立実行では同じコードと環境で、実行時間と保存先を除いた `results_sha256` を比較する。

## 非公開データの保管

機器側の原本はリポジトリ外で読み取り専用にして、原本のハッシュ、収録条件、工具・積載、校正履歴、変換履歴を同じ管理下に残す。別形式からの書き出しには新規ディレクトリを使う。
入力は通常ファイル `metadata.json` と `samples.csv` の組。入力ディレクトリ自体とファイルのシンボリックリンク、複数のハードリンクを持つファイルは拒否する。

依存関係の準備後、`uv run --offline --locked python log_intake.py "$session_dir"` で検査する。
派生データは Git 管理外の `runs/intake-*/` に所有者だけがアクセスできる形で保存する。原本と同じ保護・廃棄方針を適用し、原本、派生データ、レポート、端末出力を Git、Issue、外部サービスに送信しない。

## metadata.json

UTF-8 の JSON オブジェクト。次のキーをすべて指定し、重複や未定義のフィールドは入れない。

| キー | 内容 |
|---|---|
| `schema` | `openarm-log-v1` |
| `model_revision` | [OpenArm v10 修正版](openarm.md) の `53e914a982bcafa8af8901e7dd8be94936d651b0`。固定胴体、指はゼロで固定 |
| `kind` | 合成は `synthetic`、保存済み実測は `recorded` |
| `session_id`, `control_mode` | セッション識別子と制御モード。各々空でない文字列 |
| `clock` | 時計名 `id`、時刻の `unit`（`s`, `ms`, `us`, `ns`）、正の整数 `period_ns`（公称周期）、信号間の同期確認済みを表す真偽値 `synchronized`、受信時刻列の有無を表す真偽値 `received` |
| `joints` | 左7軸、右7軸の順の配列。各要素は `name`（`openarm_left_joint1` から 7、次に右の `openarm_right_joint1` から 7）、`side`（`left` または `right`）、URDF への符号 `direction`（整数 ±1）、URDF のゼロ姿勢に対応するセンサ角 `zero_rad` |
| `signals` | 次表の各信号名をキーに、由来 `source` と入力単位 `unit` を指定。必須信号は `q` |

| 信号名 | source | 入力単位 | 保存量 |
|---|---|---|---|
| q | joint_encoder | rad, deg | q（rad） |
| dq | joint_velocity | rad/s, deg/s | dq（rad/s） |
| joint_torque | joint_sensor | N*m, mN*m | tau または uncalibrated_torque（N·m） |
| motor_current | motor_sensor | A, mA | motor_current（A） |
| torque_command | joint_command | N*m, mN*m | torque_command（N·m） |

関節側センサ `joint_torque` に限り、`calibration` に出典 `reference`（空でない文字列）、正の倍率 `scale`、センサ座標でのバイアス `bias_Nm` を指定できる。係数とバイアスは各14要素。部分的な指定は拒否する。
SI 単位に直してから角度を `direction * (q_sensor - zero_rad)`、校正済みトルクを `direction * (sensor_Nm - bias_Nm) * scale` に変換する。速度、指令、未校正トルクには符号だけを適用する。電流はモータ側の符号を保つ。電流・指令・未校正値から `tau` は作らない。

## samples.csv と時刻

UTF-8、カンマ区切り、ヘッダーと2行以上の観測。先頭列は標本時刻 `time`、受信時刻がある場合は続けて同じ時計・単位の `received`。残りは上表の順で指定した信号ごとに14列、`q:openarm_left_joint1` のように信号名と関節名を連結する。列の自動並べ替えはしない。

- 時刻は非負の整数 ns に厳密に換算できる十進数で、int64 に収まること。標本時刻の重複・逆転、標本より早い受信時刻は拒否する。受信時刻は記録のみで、行間の重複・逆転を許す。異なる時計のオフセットは推測しない。
- 各信号は有限の数値。必須角度の欠測や列数の不一致は拒否する。任意信号の空欄は NaN として残す。文字列の NaN は拒否する。
- 標本間隔が公称周期から10%を超えてずれたら後の行の `jitter` を真とする。1.5周期を超えたらその行から `segment` を1増やす。開始値は0。補間、再標本化、平滑化、微分は行わない。

## 結果の読み方

`observations.npz` には関節名 `names`、絶対時刻 `time_ns`、任意の `received_ns`、整数差分から得た先頭からの秒数 `time`、`jitter`、`segment` と、各信号の標本数×14の配列を格納する。
`report.json` には観測できた量と単位、欠測数と制限違反数（関節順）、警告、同定に不足する信号を記録する。
入力2ファイルの読込バイト列と出力 NPZ の SHA-256 を保存する。変換の `transform_sha256` はスキーマ、メタデータ・固定 URDF・変換コードのハッシュ、Python と NumPy の版を含む `transform` をキー順に JSON 化して計算する。

| 終了値 | 扱い |
|---|---|
| 0 | 受理。同期済みで q、dq、校正済み tau がそろい、同定を保留する警告がない |
| 2 | 受理し保存。同定は保留。必要信号の不足・欠測、同期未確認、未校正トルク、周期ずれ、ギャップ、制限警告のいずれかがある |
| 1 | 入力不正または処理失敗。エラーを確認して修正する |

位置・速度は URDF の限界超過、校正済みトルクと指令は絶対値が上限に到達した時点で警告する。判定の丸め許容差は各 SI 単位で `1e-10`。電流と指令の欠測だけなら警告を残して同定候補にできる。

判定は申告された信号由来・校正情報・同期状態を前提とする。値だけの左右入れ替え、実際の時計ずれ、センサの校正精度や外力はこの検査では確定できない。同定前に収録条件と校正記録を照合し、学習用と別セッションの評価用を分ける。

校正記録と独立した参照値がそろったら、[校正と時計同期の確認](calibration.md)で補正前後の誤差を比較できる。

速度が得られる場合は保存先を[有効区間の抽出と関節加速度の推定](log-acceleration.md)に渡せる。上記の8点の見本は微分窓より短いため、加速度の動作確認にはリンク先の長い合成例を使う。
