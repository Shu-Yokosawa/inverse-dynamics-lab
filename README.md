# Inverse Dynamics Lab

双腕マニピュレータの動きを実機ログから再現し、シミュレーションと実機のずれを小さくする。質量、重心、慣性テンソル、関節摩擦を推定し、**同定に使わなかった動作のトルクと軌道をどれだけ正確に予測できるか**でモデルを選ぶ。

**実機がなくても始められる。** [実機が使える日のための予習](docs/first-session.md) では、担当者に聞くこと、ログの読み方、推定を保留する条件を合成例で練習する。依存関係の準備後に `uv run --offline --locked python log_practice.py` で試せる。

## G1 右腕モデルを生成する

Linux x86_64、CPython 3.12.3、uv を使う。リポジトリのルートで次を実行する。

```bash
uv sync --locked
uv run --locked python g1_model.py
uv run --locked python check_dynamics.py
uv run --locked python -m pytest -q
```

変換先は `.cache/g1/right_arm.urdf`。生成だけなら Python 標準ライブラリで動く。入力はリポジトリに同梱している。[右腕7軸の一覧](models/g1/right_arm.csv) と [モデルの前提・再取得の手順](docs/g1.md) を参照。

`check_dynamics.py` は [MuJoCo と Pinocchio の照合](docs/dynamics.md) を行い、33姿勢での最大誤差と合否を JSON で出力する。

タスクと進捗は [GitHub Issues](https://github.com/Shu-Yokosawa/inverse-dynamics-lab/issues) で管理する。[全体の進捗 #9](https://github.com/Shu-Yokosawa/inverse-dynamics-lab/issues/9) から各作業の前提と完了条件を確認できる。

## 両手で1つの物体を支える

[OpenArm の共持ち実験](docs/shared-support.md) では、400 g の物体の重心を動かし、左右の支え方と腕の負荷を比べる。`uv run --locked python support_study.py` の最後に表示される `support.html` をブラウザで開くと、重心・配分・内力を切り替えられる。

続く[持ち上げの制御比較](docs/lift.md)では、片端に力を受けた物体の高さと傾きを調べる。`uv run --locked python lift_study.py` が出力する `lift.html` で2方式の動きと支持力を同時に再生できる。

## G1 双腕で左右の荷重を同定する

[固定胴体14軸の実験](docs/bimanual.md) では、静止時の保持トルクから左右の追加質量を推定し、左単独・右単独・同時動作でトルク予測を検証する。無荷重時と片手だけに荷重を付けた場合を比較し、左右の取り違えも検査する。

```bash
uv run --locked python bimanual_model.py --mode both
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python bimanual_study.py
```

## OpenArm v10 の双腕モデルを検証する

[OpenArm のモデル生成と照合](docs/openarm.md) では、固定リンクを統合する前に各リンクの慣性を検査し、物理条件を満たす版で左右14軸の位置限界、手先座標、重力・動的トルクを MuJoCo と Pinocchio で比較する。展開済み URDF を同梱しているため、ROS や隣接ワークスペースは不要。

```bash
uv run --locked python openarm_model.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python openarm_study.py
```

## OpenArm v10 で左右の荷重を推定する

[双腕の荷重同定と動作試験](docs/openarm-payload.md) では、左右の手先に取り付けた球の質量を静止8姿勢から推定する。G1 と共通の手順で単独・同時動作のトルクを予測し、片手の荷重変更が反対腕に影響するかを調べる。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python openarm_payload.py
```

## 多軸回転から手先の慣性テンソルを推定する

[慣性6成分の同定と物理整合性の検査](docs/payload-inertia.md) では、静止姿勢から推定した質量・重心を固定し、球と直方体の回転運動から慣性を推定する。保存した推定値を URDF に反映し、別の軌道で検証する。半陰的 Euler の記録では、次の速度サンプルを使う前進差分を `--alignment` で確認できる。

```bash
uv run --locked python inertia_study.py --alignment
```

## 静止姿勢から手先の質量と重心 XYZ を推定する

[手先の重心推定](docs/payload-com.md) では、8姿勢の関節角と保持トルクから手先に取り付けた球の質量と重心を求める。重心を固定して質量だけを合わせた場合と、別の動作で予測精度を比較する。必要な観測は実行時に生成する。

```bash
uv run --locked python com_study.py
```

## 手先質量・粘性・クーロン摩擦を同時に推定する

[G1 右肘の摩擦同定](docs/coulomb.md) では、新しい仮想実機の観測を生成し、従来の2変数モデルとクーロン摩擦を加えた3変数モデルを同じ軌道で比較する。既存の実験ログは不要。

```bash
uv run --locked python coulomb_study.py
```

## 開ループ再生での関節限界を調べる

[0.5秒再生の診断](docs/replay-limits.md) では、通常条件の訓練・検証データを使って手先荷重と肘の粘性の影響を分ける。登録済みの観測がある環境で実行する。

```bash
uv run --locked python replay_limits.py
```

## PID と MIT モードで重力補償を比較する

[G1 右腕の制御比較](docs/mit-control.md) では、積分と重力補償を切った PID と MIT の等価性、重力補償の有無、公称モデルと同定モデルの差を調べる。登録済みの仮想実機を再現できる採点環境で実行する。

```bash
uv run --locked python control_study.py standard
uv run --locked python control_study.py small
```

## 同定した手先荷重で逆動力学補償を試す

[G1 右腕の閉ループ比較](docs/inverse-control.md) では、同じ経路を低速・高速で追従し、重力補償と逆動力学補償を公称・同定モデルで比較する。訓練用の観測から生成するため、過去の実験ログがなくても実行できる。

```bash
uv run --locked python inverse_study.py
```

## 制約付き MPC と逆動力学補償を比較する

[G1 右腕の MPC 実験](docs/mpc.md) では、10 ms 先までの関節角・角速度・トルクを制約し、2 ms ごとに指令を更新する。通常の軌道追従に加え、トルク上限を下げた場合と、解が使えず PD 制御に切り替える場合を検証する。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python mpc_study.py
```

## MPC の指令が適用期限に間に合うかを調べる

[指令の遅延と適用時刻の検証](docs/deadline.md) では、同期方式と PD 指令を先に準備する方式を同じ高速軌道で比較する。遅着した解の破棄と、到着まで直前のトルクを保持した場合の追従誤差を確認できる。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python deadline_study.py
```

## 速度ノイズ・トルク遅延・欠測の影響を測る

[M2 の観測実験](docs/observation-study.md) では真の加速度を推定側から隠し、観測速度の中心差分と Savitzky–Golay 法を比較する。下記の実験ループと同じ登録済みデータを使う。

```bash
uv run --locked python observation_study.py small
uv run --locked python observation_study.py standard
```

## 訓練軌道を自動で比較する

[Issue #6 のローカル実験ループ](docs/experiment-loop.md) は、両軌道・低速のみ・高速のみの3条件を検証データで比較し、各結果を再現してから次へ進む。登録したデータが手元にある環境で次のように実行する。

```bash
uv run --locked python experiment_loop.py small
uv run --locked python experiment_loop.py standard
```

通常条件の `standard` は角度の評価保留を終了コード2で通知する。入力は Git 管理外の `runs/` にある登録済みの訓練・検証データ。新しいクローンだけでは実行できない。

## 画面なしで試行を記録・再現する

```bash
first=$(uv run --locked python lab.py run experiments/g1_smoke.json) &&
second=$(uv run --locked python lab.py replay "$first") &&
uv run --locked python lab.py compare "$first" "$second"
```

右腕を0.5秒間シミュレーションし、時刻・角度・速度・加速度・入力トルクの最大絶対誤差を比較する。記録は `runs/` 配下の試行ごとに保存する。[記録形式と再現手順](docs/trials.md) を参照。

## 付加質量と粘性の同定実験

**右手に取り付けたおもりの質量と、肘の粘性摩擦を見分けられるか。**

```bash
out=$(uv run --locked python lab.py dataset) &&
cat "scoring/${out##*/}/diagnostics.json"
```

このコマンドは採点担当が実行する。PID で4条件の保持・往復運動と静止対照を生成し、訓練軌道の感度を検査する。推定側には `$out/train/` だけを渡す。[データの分割と再生成手順](docs/pid-dataset.md) を参照。

推定側で `uv run --locked python identify.py train delta.json` を実行する。採点側は差分を読み込み、未使用軌道のトルクと0.5秒ずつの角度再生を比較する。[推定・採点の手順と結果](docs/m1-evaluation.md) を参照。

[Unitree G1 の公式モデル一覧](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/README.md)から、可動指なし・左右各7軸の [g1_29dof_mode_11.urdf](models/g1/g1_29dof_mode_11.urdf) を使用する。実機の購入や機種は未定。

1. 胴体を世界座標に固定し、右腕7軸だけを可動にする。手先に形状と取付位置が既知のおもりを加え、肘の粘性を変えた仮想実機を作る。
2. 複数の姿勢保持と往復運動を行う。推定器には公称モデル、観測、取付条件だけを渡す。おもりの質量と粘性の変更量は採点側が保持する。
3. 推定した差分を公称モデルに適用し、別の動きでトルク予測と0.5秒先までの軌道再生を比較する。無変更の仮想実機でも試し、存在しない差を作っていないか調べる。

姿勢を変えるとおもりが作る重力トルクが変わり、同じ姿勢で往復すると粘性摩擦の向きが変わる。この二つを切り分けられたら、未知の重心や慣性にも広げる。

## ロードマップ

| 段階 | 作るもの・試すこと | 次へ進む判断材料 |
| --- | --- | --- |
| M0 再現基盤 | CPU・画面なしで動く G1 右腕、実験設定と記録、最小の自動テスト | 別環境で同じモデルを生成でき、関節順・手先姿勢・静止時と運動時のトルクの照合が通る |
| M1 最小同定 | 上記の2変数の推定、PID によるデータ生成、未使用軌道での比較レポート | 真値回復と予測改善の両方を確認。無変更、励起不足、単位間違いもテスト |
| M2 実機に近い観測 | 加速度の推定、クーロン摩擦、遅延・ノイズ・欠測、重心と慣性の段階的な同定 | 推定可能な組合せと不確かさを示し、物理的に成立する差分を再読込できる |
| M3 双腕と別機種 | G1 の左右単独・同時動作、OpenArm v10 への移植、既知荷重の変更 | 左右の取り違えや干渉を検出。機種ごとに公称値との比較を再現し、悪化した条件も残す |
| M4 実機ログの予習 | 合成ログで受入、校正の確認、区間抽出を体験し、同定と別セッションでの評価を計画する | 信号の由来と必要な収録条件を説明し、推定できる量と保留する理由を判断できる |
| M5 協調操作 | シミュレーションで共持ち、次に可動胴体を導入 | 物体の姿勢・把持力・左右の内力を評価。外力を説明できない試行は剛体同定から分離 |

制御比較は M1 から並行する。実機を使える機会があれば、M4 の手順で実測の校正・推定・再生を検証し、改善幅とばらつきを報告する。M5 は M3 後の独立した拡張で、固定胴体・非接触の同時動作だけでは腕間の力の伝達は検証できない。

## 使う道具と既存資産

- Python、NumPy、SciPy、pytest を基本とし、M0 で Python と依存パッケージの動作する組合せを固定する。初期実験には GPU や ROS 環境を要求しない。
- [MuJoCo](https://mujoco.readthedocs.io/en/stable/python.html) が仮想実機と順動力学再生を担い、[Pinocchio](https://gepettoweb.laas.fr/doc/stack-of-tasks/pinocchio/devel/doxygen-html/namespacepinocchio.html) が逆動力学と回帰行列を担う。共通の URDF から両者を作り、変換誤差を同定前に検出する。
- OpenArm v10 は[上流版と指の慣性修正版](docs/openarm.md) の展開条件とハッシュを固定する。手元の `openarm_gazebo` は ROS 2 Jazzy / Gazebo Harmonic の双腕検証にも使える。
- 確認した `openarm_gazebo` の `openarm_gz.ros2_control.xacro` は腕の位置指令と位置・速度状態を扱う。現状で比較できるのは主に運動学と位置応答。トルク比較には別途、入出力経路と単位の検証が必要になる。

## 実験と開発の進め方

- [Inverse Physics と実機ログの同定手順](docs/identification.md) で、観測から推定できる量とモデルの合否を決める。
- [制御比較の実験計画](docs/control.md) で、PID、MIT モード、逆動力学補償、MPC を同じ仮想実機で比較する。
- [エージェント分担と実装順](docs/harness.md) で、上位モデルが計画し、実装と独立レビューを別々に進める。最初の作業は T01 のモデル固定と検査。
