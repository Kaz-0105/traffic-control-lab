# 学習計画（DRL）

DRL を「どのレイアウト・流入で何エピソードずつ，どの順に学習するか」を書いたファイル。
`training/` の仕組み（`uv run python -m training ...`）がこれを読んで，ブロックごとに `config.yaml` を書き換えて `main.py` を実行する。

- 1 ブロック = (レイアウト, 流入, 時間) を固定した 1 回の `main.py` の実行。レイアウトは起動時に読み込むので，ブロックごとに実行し直す（ε の割り当てのずれもブロックごとに 0 に戻る）。
- 学習済みのエピソード数から続きのブロックを選ぶので，止まっても同じコマンドで続きから始まる。
- Claude Code では，会話で作るなら `/drl-plan`，回すなら `/drl-train`。

## 書き方

```yaml
name: config_1          # 計画の名前。記録は data/drl/_training/<name>/ に置く
description: |                  # 何のための学習か（記録にも残る）
  ...
backend: vissim                 # 任意。vissim（既定）か sumo。sumo なら記録と保存先は data/sumo/drl/ の下
retries: 2                      # ブロックが進まなかったとき実行し直す回数（既定 2）
stall_hours: 2                  # status でこの時間エピソードが増えなければ知らせる（既定 2）

overrides:                      # 全ブロックで config.yaml に上書きする値（ドット区切りのキー）
  controller.drl.reward.common.gamma: 0.8
  ...

sets:
  # 組み合わせ: layouts × turn_ratios × inflows を episodes_per_block ずつ
  - name: 7交差点
    episodes_per_block: 10
    order: layout_major         # layout_major: レイアウト → 右左折率 → 流入の順（既定），inflow_major: 流入が外側
    layouts: [7-4-1, 7-4-1-short-branch]
    turn_ratios: [per_intersection_1-7]   # 右左折率のパターン（layout/README.md）。どのレイアウトにもあるものにする
    inflows: [balanced_700, main-minor]
    duration_seconds: 500       # 任意。書かなければ overrides か config.yaml の値
    snapshot_after: true        # 任意。このセットが終わったらモデルを data/drl/_snapshots/<name>/ep<N>/ にコピー

  # 個別: ブロックを 1 つずつ並べる
  - name: 9交差点の長い時間
    blocks:
      - {layout: 9-4-1, turn_ratio: all_5, inflow: balanced_800, episodes: 5, duration_seconds: 1000}
```

- エピソード番号は計画の先頭からの累計。セットは書いた順に続く。
- `controller.type: drl`，`mode: train`，`stopping`（`type: episode`，`episodes` = ブロックの最後のエピソード），`experiment.layout` / `inflow` / `turn_ratio`，`config_reload_enabled: false` は自動で書く。overrides にはレイアウト・流入・右左折率・stopping.episodes を書かない。
- `simulation.backend` は計画の `backend` から自動で書く（`config.yaml` の値は使わない）。overrides には書かない。
- `backend: sumo` の計画は，記録・保存先・スナップショットが `data/drl/` ではなく `data/sumo/drl/` の下になる（以下の `data/drl/` を読み替える）。SUMO の依存が要るので，コマンドは `uv run --group sumo python -m training ...` で実行する（[docs/operations/sumo.md](../../docs/operations/sumo.md)）。
- overrides のキーは `config.yaml` にあるものだけ（打ち間違いを防ぐため，ないキーは誤りにする）。
- **学習の途中で計画の overrides を変えない。** モデルの保存先（`data/drl/simulator_*/config_*`）は設定で決まるので，ネットワーク・報酬・状態量などを変えると別のモデルになる。変わったことに気づくと実行は止まる。

## コマンド

```bash
uv run python -m training show   config_1    # ブロックの表，config.yaml と違う値，誤り
uv run python -m training trial  config_1    # 最初のブロックを 1 エピソード・200 秒だけ回す（作ったものは消す）
uv run python -m training run    config_1 config_2   # 順に実行（数日かかる）
uv run python -m training status config_1    # 進み具合，元の学習曲線との比較，気になる点
uv run python -m training plot   config_1    # 学習曲線の図（data/drl/_training/<name>/curve.png）
uv run python -m training stop                       # 実行中のブロックが終わったら止める（--backend sumo で SUMO の学習だけ）
```

実行中は `config/config.yaml` が書き換わる（もとの内容は `config/config.yaml.training-backup`。終わる・止まる・失敗すると戻る）。学習は worktree で回し，メインの作業ディレクトリでは回さない。

## 抽出の偏りを見る

リプレイバッファの抽出（`priority` の設定）で，新しいデータが使われる割合や，\|TD 誤差\| の大きいデータと小さいデータの使われ方の差を計算する。本番と同じ抽出のコードを使う。

```bash
uv run python -m training sampling                                        # config.yaml の設定と以前の方法を比べる
uv run python -m training sampling --size 20000 200000 --alpha 0.6 1.0 --draws-ratio 0 2 5 10
uv run python -m training sampling --checkpoint data/drl/simulator_1/config_1   # 学習で測った |TD 誤差| を使う
```

目安は，下位 10% の平均比が 1/3 以上で，一度も使われないデータがほぼ 0%。学習中の値は `session.csv` の `sampling_top_bottom_ratio`・`sampling_bottom_share` に残る（最初の周期が終わるまでは途中の値か空）。

## 学習データの保存先（data/drl/simulator_*/config_*/）

| ファイル | 内容 |
| --- | --- |
| `checkpoint/latest.pth` | 再開に使う状態（モデル・オプティマイザ・優先度・記録）。ほかのファイルはここから作り直せる |
| `model/q_net.pth`，`model/history/ep<番号>.pth` | 最新のモデルと，途中のモデル（`outputs.drl.checkpoint_interval` ごと） |
| `buffer/data_*.h5` | 学習データ（1 件 1 行） |
| `session/` | エピソードごとの記録（CSV）と，実行ごとのコミット・設定（`runs.csv`，`runs/<番号>.yaml`） |

### 以前の形の学習データを変換する

2026-12-26 より前の学習データは，そのまま `test` に使える。続きを学習するときは，先に変換する。

```bash
uv run python -m objects.controllers.drl.convert --dry-run   # 何を変換するかだけ表示
uv run python -m objects.controllers.drl.convert             # 変換（--backend sumo で data/sumo/drl）
```

元の値と一致することを確かめてから入れ替え，元のファイルは各ディレクトリの `legacy/` に残す。問題なく学習を続けられることを確かめたら，`legacy/` は消してよい。バッファの分だけ空き容量が要る（1 モデル最大 1 GB 程度）。

## 記録（data/drl/_training/<name>/）

| ファイル | 内容 |
| --- | --- |
| `state.json` | 状態（running / finished / stopped / failed），保存先，ブロックごとの開始・終了時刻と実行回数 |
| `runner.log` | 何をいつ実行したか |
| `logs/block_XX_tryN.log` | ブロックごとの `main.py` の出力 |
| `curve.png` | `plot` の図 |
