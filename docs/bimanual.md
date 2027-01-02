# G1 双腕の荷重同定と左右の独立性

片手に既知の形状のおもりを付けたとき、どちらの手に何 kg 増えたかを静止姿勢から推定する。次に、静止時の推定値で動作中のトルクを予測し、荷重を考慮しない公称モデルと比較する。

同じ推定・制御・採点処理を別機種で試す手順は [OpenArm v10 の双腕荷重同定](openarm-payload.md) を参照。

## モデルの生成と実行

Linux x86-64 でリポジトリのルートから実行する。入力は同梱の [G1 の固定版](g1.md) を使う。過去の試行ログや ROS は不要。

```bash
uv sync --locked
uv run --locked python bimanual_model.py --mode left
uv run --locked python bimanual_model.py --mode right
uv run --locked python bimanual_model.py --mode both
uv run --locked python -m pytest -q tests/test_bimanual_model.py tests/test_bimanual_study.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python bimanual_study.py
```

[生成器](../bimanual_model.py) は `.cache/g1/` に `left.urdf`、`right.urdf`、`both.urdf` を出力する。実験では毎回メモリ上で再生成し、[軸順と SHA-256](../models/g1/bimanual.json) を照合する。右腕版は従来の `g1_model.py` と同じバイト列。元の右腕だけの試験に戻すには `uv run --locked python inverse_study.py` を使う。

双腕版の配列は先頭7列が[左腕](../models/g1/left_arm.csv)、後半7列が[右腕](../models/g1/right_arm.csv)。各腕は肩 pitch・roll・yaw、肘、手首 roll・pitch・yaw の順。軸、座標変換、可動範囲、慣性には各側の元の URDF 定義を使う。可動軸以外は関節角ゼロで固定し、固定リンクの質量と慣性を残す。メッシュと衝突形状は取り除く。

## 同定と検証を分ける

1. 無荷重、左手に 0.12 kg、右手に 0.12 kg の3条件を用意する。おもりは半径 0.04 m の一様な球で、各 `rubber_hand` 座標の +X 方向 0.08 m に固定する。位置と形状は既知で、追加質量2個が未知量となる。
2. MuJoCo で静止8姿勢の保持トルクを生成する。[推定器](../bimanual_fit.py) は一時ディレクトリの別プロセスで公称 URDF と関節名・角度・保持トルクを読む。各手先の座標系で単位質量を支える力を f、荷重位置を r とすると、質量1 kg あたりの関節トルクは `Jᵀ [f, r × f]`。左右の列を並べ、公称重力を引いた観測に最小二乗で当てはめる。ランク2と条件数100以下を要求し、±1e-8 kg 内の丸め誤差をゼロとして扱う。
3. [制御器](../bimanual_trial.py) は推定した質量と既知の形状から再構成したモデルで、[目標の逆動力学とPD](inverse-control.md) を計算する。ゲインは左右共通でトルクは各関節の上限で制限する。実機の駆動は行わない。
4. 各荷重で左単独・右単独・同時動作の計9試行を行う。2 ms 周期で 0.5 秒保持後、2 秒間運動する。右は C3 の高速経路、左は低速経路の前半を使い、左の目標だけ肩 roll・yaw と手首 roll・yaw の符号を反転する。単独試行の反対腕には開始姿勢の保持を指令する。摩擦、観測雑音、信号遅延はゼロ。
5. [採点器](../bimanual_study.py) は同じ積分直前の角度・角速度・加速度で各モデルのトルクを計算する。動的採点にはシミュレータの加速度を使う。公称と同定後の比較は同じ観測に対する予測誤差であり、2種類の制御器で走らせた軌道の比較とは異なる。

## 出力と検査

表示された `scoring/bimanual-<id>/report.json` の `completed` で完走、`summary.passed` で数値判定を確認する。1組180秒。生の観測、推定結果、時系列は Git 管理外に置く。再現時は同じ環境で `results_sha256` を比較する。

| 項目 | 内容 |
| --- | --- |
| `training` | 推定質量は左、右の順で kg 表記。各手の絶対誤差は 1e-6 kg 以下 |
| `trials` | 全時刻・14軸のトルク RMSE、腕別のトルク RMSE とピーク、保持区間を除いた角度 RMSE。荷重あり全試行で予測改善、無荷重の悪化は 1e-6 N·m 以内 |
| `summary` | MuJoCo と Pinocchio の逆動力学、14軸と独立7軸の逆動力学、適用トルクとの最大絶対差は各 1e-6 N·m 以下 |
| `independence` | 同じ側の単独・同時動作の角度差は 1e-8 rad 以下。片側荷重による変化は反対腕で 1e-8 N·m 以下、荷重側で 1e-3 N·m 超 |
| `fault_max_Nm` | 左荷重の同時動作ログに対し、トルク左右交換、状態左右交換、左肩2軸の順序交換、左肩 pitch のトルク符号反転、荷重位置の左右交換を個別に試す。各最大残差が 1e-6 N·m を超えることを確認する |

この検査は固定胴体・非接触で左右が独立という前提を利用する。誤配線の検査は一方の信号だけが誤った場合を想定する。実際の腕同士の衝突、可動胴体を介した連成、共持ち時の力の伝達、両腕の信号が一貫して入れ替わった場合は別途検証する。採否と独立レビューは [Issue #18](https://github.com/Shu-Yokosawa/inverse-dynamics-lab/issues/18) に記録する。
