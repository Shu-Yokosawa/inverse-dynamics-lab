# 画面なしで G1 右腕の試行を再現する

[環境構築](g1.md) 後にリポジトリのルートで実行する。CPU のみで動作する。各試行は固有のディレクトリを作り、以前の試行を上書きしない。

```bash
set -e
first=$(uv run --locked python lab.py run experiments/g1_smoke.json)
cat "$first/manifest.json"
second=$(uv run --locked python lab.py replay "$first")
uv run --locked python lab.py compare "$first" "$second"
```

`run` と `replay` の標準出力は保存先のパス。既定の保存先は Git 管理外の `runs/<UTC日時>-<識別子>/` で、`--runs-dir` で変更できる。`replay` は保存した設定で新たに積分し、元の観測と比較する。`compare` は積分せず、保存済みの2試行の比較結果を JSON で出力する。

## 別の作業環境で再現する

実装が同じ版にコミットされていることを確認し、上の `first` を使う。以下は同じマシンの別ディレクトリと新しい仮想環境での例。別マシンで試す場合は、元の試行ディレクトリをファイルごと移す。

```bash
set -e
original=$(realpath "$first")
dest=$(mktemp -d)
git clone --quiet --no-hardlinks . "$dest/lab"
cd "$dest/lab"
uv sync --locked
reproduced=$(uv run --locked python lab.py replay "$original")
uv run --locked python lab.py compare "$original" "$reproduced"
uv run --locked python -m pytest -q
```

元の設定ファイルや生成済み URDF のキャッシュは不要。実行コードと環境は現在のものを使い、元の Git 版への切替は自動で行わない。結果を解釈するときは両方の記録の版とハッシュを確認する。

## 記録の読み方

| ファイル | 内容 |
| --- | --- |
| `config.json` | [入力設定](../experiments/g1_smoke.json) のコピー。軸順、単位、初期角、乱数シード、積分刻み、ステップ数、タイムアウトを含む |
| `manifest.json` | 開始・終了の UTC 時刻、経過秒、終了理由、Git 版と変更の有無、環境、入力・コード・依存ロック・観測の SHA-256。再現時には比較結果も記録 |
| `observations.npz` | NumPy の float64 配列。`time` は長さ N の秒、`q`、`dq`、`ddq`、`tau` は N 行7列で、それぞれ rad、rad/s、rad/s²、N·m |

既定の試行は刻み 0.002 秒で250ステップ。各行は**積分前**の状態とその時点での入力・加速度を表す。時刻は 0 から 0.498 秒までで、最後の積分後の 0.500 秒は観測行に含めない。

[シミュレーション](../g1_trial.py) は初速ゼロから MuJoCo の半陰的 Euler 法で積分する。軸ごとに乱数シードから位相を選び、1 Hz、振幅 1 rad/s² の正弦波を質量行列でトルクに換算し、重力などのバイアス項を加える。これを関節に直接加えた値が `tau`。この方法は同じモデルで入力生成と運動計算を行うため、用途を記録・再現の確認に限る。実機のトルク計測や未知の質量の同定は別実験で行う。

## 合否と失敗時の確認

同じ設定と URDF の試行で、全時刻・全軸にわたる最大絶対差を系列ごとに計算する。5系列がすべて各 SI 単位で 1e-10 以下なら合格。設定やモデルが違う場合は比較を拒否する。基準版と予算は [Issue #3](https://github.com/Shu-Yokosawa/inverse-dynamics-lab/issues/3#issuecomment-8270821606) に記載している。

成功時は終了コード 0。失敗時は非ゼロで標準エラー出力に理由を表示する。`run` と `replay` では `manifest.json` の `reason` が `completed`、`failed`、`timeout` のいずれかになる。失敗した試行や記録の破損がある試行を比較元には使えない。

- 単位ラベル、関節名と順番、配列の形、有限値、初期状態、時刻の単調増加と刻みを検査する。ラベル自体が正しく値だけが異なる場合、単位や左右の自動判別はできない。テストでは積分式と Pinocchio の逆動力学でも記録の整合性を検査する。
- 関節限界、速度・トルク上限、拘束・接触、MuJoCo の警告を検出すると停止する。
- `timeout_s` はシミュレーション用の子プロセスを起動後に待つ実時間の上限。既定は10秒で、超過時は子プロセスを終了させる。親プロセスによる環境確認、記録の読込や比較の時間は含まない。
