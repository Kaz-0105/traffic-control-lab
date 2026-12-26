# SUMO で実験する（Vissim のない PC）

Vissim の代わりに Eclipse SUMO（1.29.0）で同じ流れ（`main.py` → 結果の保存 → 分析・学習）を回す手順。
設計と進み具合は docs/design/sumo-backend.md。

**SUMO の結果は，Vissim の結果と値をそろえる照合（M4）がまだ終わっていない。** 手法の動作確認・DRL の学習の試行・分析の準備に使い，論文の数値には Vissim の結果を使う。

## 1. 導入

SUMO の Python パッケージ（`eclipse-sumo`，`traci`，`sumolib`，`libsumo`）は依存グループ `sumo` に入っている。SUMO を別に入れる必要はない（`SUMO_HOME` も要らない）。

```bash
uv sync --group sumo
uv run --group sumo python -c "import traci, sumo; print(sumo.SUMO_HOME)"
```

- `uv sync`（`--group sumo` なし）を実行すると SUMO のパッケージが消える。以下のコマンドはすべて `uv run --group sumo ...` で実行する。

## 2. 道路網の変換

Vissim のレイアウト（`.inpx`）は，起動時に自動で SUMO の道路網に変換する（`netconvert`）。結果は `data/sumo_cache/`（git 管理外）にキャッシュし，`.inpx`・SUMO の版・変換の設定が変わらなければ作り直さない。

前もって変換して検査だけしたいとき:

```bash
uv run --group sumo python -m objects.simulator.backends.sumo.conversion 7-4-1 9-4-1       # レイアウトを指定
uv run --group sumo python -m objects.simulator.backends.sumo.conversion                    # すべて（legacy を除く）
uv run --group sumo python -m objects.simulator.backends.sumo.conversion 7-4-1 --force     # キャッシュを無視して作り直す
```

- `NG`（変換の失敗）か `CONFLICT`（同じフェーズで青になる進路どうしが交差する）と出たレイアウトは SUMO では回せない。今は `7-4-3`（以前の `7-4-1-nb`）だけが `CONFLICT` になる。

## 3. 実行

`config/config.yaml` の `simulation.backend` を `sumo` にして，いつもどおり実行する。

```yaml
simulation:
  backend: sumo
  sumo:
    gui: false          # true にすると sumo-gui で見ながら回す
    interface: traci    # libsumo にすると 1 割ほど速い（結果は同じ）
```

```bash
uv run --group sumo main.py
```

- 手法（`controller.type`）・レイアウト・流入の選び方は Vissim と同じ。
- 希望速度・右左折の速度・車種の割合は Vissim と同じ設定（`roads.csv` の `max_speed`，`simulation.traffic`，`config/meta/vehicles.csv`）から決める（設計）。`simulation.sumo` のほかの値（車長，テレポート）は暫定。M4 で Vissim と照合して決める。
- 終わると `sumo: {'departed': ..., 'arrived': ..., 'teleports': 0, 'collisions': 0, ...}` が出る。`teleports` や `collisions` が 0 でなければ報告する。
- 動作確認では `simulation.duration_seconds` を 200 秒程度に短くする。変えた `config.yaml` はコミットしない。

## 4. 結果の置き場所

Vissim の結果と混ざらないように，SUMO の結果は `data/sumo/` の下に置く（git 管理外）。

| 内容 | Vissim | SUMO |
| --- | --- | --- |
| 評価指標 | `data/performance_metrics/` | `data/sumo/performance_metrics/` |
| DRL の学習（モデル・`session.csv`） | `data/drl/` | `data/sumo/drl/` |
| 学習計画の記録 | `data/drl/_training/` | `data/sumo/drl/_training/` |
| 分析の出力 | `data/analysis/reports/` | `data/sumo/analysis/reports/` |
| 変換した道路網 | - | `data/sumo_cache/` |

## 5. 分析

`--backend sumo` を付けると，`data/sumo/` の結果を読み，図・表を `data/sumo/` の下に出す（Vissim の図を上書きしない）。

```bash
uv run python -m analysis --backend sumo catalog
uv run python -m analysis --backend sumo run sumo_check   # 7-4-1 の SCOOT と Max-Pressure（標準・改良版）を並べる確認用のレポート
uv run python -m analysis --backend sumo run <レポート>
```

- 論文用のレポート（`single_7-4-1` など）は Vissim の結果の設定で手法を選ぶので，SUMO の結果では空になることがある。SUMO 用には [config/analysis/reports/sumo_check.yaml](../../config/analysis/reports/sumo_check.yaml) のように手法の条件を書いたレポートを使う。

## 6. DRL の学習

学習計画（`config/training/*.yaml`）に `backend: sumo` を書く。書き方は [config/training/README.md](../../config/training/README.md)。

```yaml
name: sumo_7x
backend: sumo
sets:
  - episodes_per_block: 10
    layouts: [7-4-1]
    inflows: [balanced_800]
```

```bash
uv run --group sumo python -m training trial sumo_7x
uv run --group sumo python -m training run   sumo_7x
uv run --group sumo python -m training stop --backend sumo
```

- `1-4-1` は ε の割り当て（`epsilons.csv`）がないので DRL を回せない（Vissim と同じ）。

## 7. テスト

```bash
uv run --group sumo pytest -m sumo   # SUMO で実際に回すテスト（数十秒）
```

普段の `uv run pytest` には SUMO を使うテストは入らない（変換・指標の計算の単体テストは入る）。

## 8. Vissim との違い（わかっているもの）

| 項目 | 違い |
| --- | --- |
| 黄信号 | 青から直接赤にする。停止線の手前の車が急ブレーキの警告を出すことがある |
| 車種・希望速度 | 希望速度・右左折の速度・車種の割合は Vissim と同じ設定から決める。車長（4.5 m の乗用車，10 m の大型車）は暫定 |
| 指標 | 計測の窓・待ち行列の判定は Vissim の設定に合わせて計算しているが，値が一致するかは未確認 |
| 回せないレイアウト | `7-4-3`（以前の `7-4-1-nb`） |
