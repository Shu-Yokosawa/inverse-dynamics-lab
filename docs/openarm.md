# OpenArm v10 双腕モデルの生成と検証

## 再現方法

Linux x86-64、CPython 3.12 でリポジトリのルートから実行する。モデルの読み込みと検証は同梱の展開済み URDF だけで完結する。メッシュ、ROS、CAN、実機への接続は使わない。

```bash
uv sync --locked
uv run --locked python -m pytest -q tests/test_openarm_model.py tests/test_openarm_inertia.py
uv run --locked python openarm_model.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --locked python openarm_study.py
```

[生成器](../openarm_model.py) の `prepare()` は修正版のハッシュと慣性を検査して固定指の URDF を返す。CLI の出力は `.cache/openarm/v10.urdf`。上流版は静的な比較資料として扱う。[検証器](../openarm_study.py) は `scoring/openarm-<id>/report.json` に版ごとの判定と数値を残す。終了コードは修正版が合格すると0、試験未完了なら1、完了して修正版が不合格なら2となる。

このモデルに手先荷重を追加して角度とトルクを検証するには、[双腕の荷重同定と動作試験](openarm-payload.md) を参照。

## 出所と変更

| 版 | リポジトリとコミット | 展開済みファイル |
| --- | --- | --- |
| 比較用の上流版 | [enactic/openarm_description e1e52ce](https://github.com/enactic/openarm_description/commit/e1e52ce9853650346c0ce047dd371a7fefcbf284) | [upstream.urdf](../models/openarm/upstream.urdf) |
| 修正版 | [Shu-Yokosawa/openarm_description 53e914a](https://github.com/Shu-Yokosawa/openarm_description/commit/53e914a982bcafa8af8901e7dd8be94936d651b0) | [corrected.urdf](../models/openarm/corrected.urdf) |

両ファイルは Enactic, Inc. の記述に由来し、[Apache License 2.0 の原文](../models/openarm/LICENSE.txt) を同梱する。Xacro を展開し、環境依存の生成元パスを取り除いて XML の整形と出所の注記を行った。メッシュ参照は展開済みファイルに残るが、メッシュ自体は配布しない。展開後、固定指への変換後、ライセンスの SHA-256 は [model.json](../models/openarm/model.json) に記録する。

[指の修正](https://github.com/Shu-Yokosawa/openarm_description/commit/8058561eb858c96cbc5e6edffb77ceca4fb9cd66) は `config/hand/openarm_hand/inertials.yaml` の各指の ixy、ixz、iyz を 1e-6 から 0 kg·m² に変更する。その後の Gazebo 用切替はロボットと ros2_control の Xacro に関わる。下記の条件では、出所の注記を除く展開結果の差が4本の指の3成分ずつに限られることをテストで照合する。比較は上記2コミットに限る。

## Xacro からの再展開（任意）

両コミットを含むローカルの Git クローンを指定する。次は新しいクローンを使う例。手元のファイルに未コミット変更があっても、スクリプトは各コミットから `git archive` で取り出した `urdf/`、`config/`、`LICENSE.txt` を使う。

```bash
git clone --no-checkout --filter=blob:none https://github.com/Shu-Yokosawa/openarm_description.git .cache/openarm-source
git -C .cache/openarm-source fetch origin 53e914a982bcafa8af8901e7dd8be94936d651b0
uv run --no-project --python .venv/bin/python --with xacro==2.1.1 --with PyYAML==6.0.3 python openarm_expand.py .cache/openarm-source
```

[再展開スクリプト](../openarm_expand.py) は `$(find openarm_description)` の参照先を一時展開先に限定し、`urdf/robot/v10.urdf.xacro` を処理する。引数は `bimanual=true hand=true ee_type=openarm_hand ros2_control=false`、修正版のみ `sim_gazebo=false` を追加する。ほかは各版の既定値を使う。両方の URDF とライセンスのバイト列を照合し、差があれば終了する。同梱データは上書きしない。

## 座標と慣性の検査

- `world` に胴体を固定し、左右の指4軸をそれぞれ直動位置0 mに固定する。元の原点と慣性は残し、指の軸・限界・mimic、全リンクの表示・衝突形状は計算用モデルから除く。
- 関節ベクトルは `openarm_left_joint1` から `joint7`、続けて右の同順。joint1 と joint2 は左右で限界が異なる。joint7 のローカル軸は左が −Y、右が +Y。TCP は `openarm_left_hand_tcp` と `openarm_right_hand_tcp`。いずれも link7 から手の取付部を経てローカル +Z 方向に 0.1801 m 進んだ点にある。
- [物理検査](../openarm_inertia.py) は固定関節を統合する前に慣性を持つ23リンクの質量と主慣性が正であることを確認する。最大主慣性がほかの2つの和を超える量の許容差は `max(1e-12, 1e-9 × 最大主慣性)` kg·m²。違反した版は動力学エンジンに渡さず、`invalid` にリンク名を残す。慣性の自動修正は行わない。
- `wrist_change` は各版の link7、手、指の慣性を回転と平行軸の定理で合成し、修正版から上流版を引いた値。慣性は合成重心まわり、成分は link7 座標で表す。上流版の値は変更量の算出にだけ使う。
- `dynamics.inventory` は14軸の名前、ローカル軸、下限・上限・速度・トルク限界、固定部を含めた質量・重心・慣性を持つ。`moving_mass_kg` は可動リンク群の合計で、固定胴体と左右の link0 は含まない。MuJoCo の関節トルク直接入力に速度やトルクの上限は自動適用されないため、これらは URDF と Pinocchio で照合する。

## 力学照合と判定

joint4 の下限が0 radのため、初期比較姿勢を全軸の可動範囲の中点とする。さらに乱数シード19001、各軸の可動範囲の10〜90%から32姿勢を選ぶ。各姿勢で静止時と、角速度 ±2 rad/s、角加速度 ±5 rad/s² での必要トルクを照合する。両手の TCP は MuJoCo の手首姿勢と固定変換から復元し、Pinocchio のフレームと比較する。ワールド座標における軸の向きは各手の角速度ヤコビアンと比較し、反対腕の列がゼロであることも調べる。

許容差は関節限界・軸・質量が各 SI 単位で 1e-9、重心・慣性・TCP 位置が 1e-8、姿勢が 1e-7 rad、重力・動的トルクが 1e-6 N·m。計算結果は `results.<版>.dynamics.maximum`、合否は `results.<版>.passed` を参照する。独立再現は `results_sha256` を照合する。エンジン間の一致は実機の慣性精度を保証しない。採用範囲、レビューと残課題は [Issue #19](https://github.com/Shu-Yokosawa/inverse-dynamics-lab/issues/19) に記録する。
