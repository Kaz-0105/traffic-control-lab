# traffic-control-lab

交通を制御する手法を，同じ道路網・同じ交通量で動かして比べるためのシミュレーターです。今は信号機制御の手法に対応しています。PTV Vissim を COM API 経由で動かします。Vissim がない環境では，オープンソースの [Eclipse SUMO](https://eclipse.dev/sumo/) でも動作を試せます。

## 使える制御手法（信号機制御）

| 手法 | `controller.type` | 概要 |
| --- | --- | --- |
| 深層強化学習 | `drl` | Ape-X ベースの DQN（PyTorch）。交差点ごとのエージェントが現示（青にする方向の組み合わせ）を選ぶ |
| モデル予測制御 | `mpc` | 少し先までの交通を予測し，待ち車両が減る現示の並びを最適化で求める |
| SCOOT | `scoot` | 公開文献に沿った再現。上流の感知器の台数から，青時間の配分・交差点間のずれ・周期を少しずつ調整する |
| 旧 SCOOT | `scoot_legacy` | 以前の簡易な実装。比較用 |
| Max-Pressure | `max_pressure` | 上流と下流の車両数の差が最も大きい現示を選ぶ（Varaiya, 2013）。標準の計算と，動ける車だけを数える改良版がある |

SCOOT は公開文献をもとにした独自の再現で，製品版の SCOOT とは異なります。

## 必要なもの

| | Vissim で動かす | SUMO で試す |
| --- | --- | --- |
| OS | Windows | Windows で動作を確認 |
| シミュレーター | PTV Vissim 2021（ライセンスが必要） | 不要（下の手順で一緒に入る） |
| Python | 3.14（[uv](https://docs.astral.sh/uv/) が自動で用意） | 同じ |
| GPU | 任意。CUDA があれば DRL で使う | 同じ |

## SUMO で試す

1. 依存パッケージを入れます。

   ```bash
   uv sync --group sumo
   ```

2. [config/config.yaml](config/config.yaml) の次の値を変えます。初期設定は Vissim での DRL の学習なので，まずは学習の要らない手法で試すのがおすすめです。

   ```yaml
   simulation:
     duration_seconds: 200
     backend: sumo
   controller:
     type: max_pressure
   ```

3. 実行します。

   ```bash
   uv run --group sumo main.py
   ```

結果は `data/sumo/performance_metrics/` に保存されます。詳しくは [SUMO で実験する](docs/operations/sumo.md) を見てください。

> SUMO の結果は，Vissim の結果との照合が終わっていません。動作の確認や試行に使い，Vissim の結果と直接比べないでください。

## Vissim で動かす

```bash
uv sync
uv run main.py
```

`config/config.yaml` の `simulation.backend` を `vissim`（初期値）にしておきます。Vissim が起動し，道路網を読み込んで制御を始めます。結果は `data/performance_metrics/` に保存されます。

## 設定

よく変える項目は次のとおりです。すべての項目の説明は [config/README.md](config/README.md)（[English](config/README.en.md)）にあります。

| キー | 内容 | 例 |
| --- | --- | --- |
| `controller.type` | 制御手法 | `max_pressure` |
| `experiment.layout` | 道路網 | `7-4-1` |
| `experiment.inflow` | 流入量のパターン | `balanced_800` |
| `experiment.turn_ratio` | 右左折率のパターン | `per_intersection_1-7` |
| `experiment.seed` | 乱数シード | `1` |
| `simulation.duration_seconds` | シミュレーションの長さ（秒） | `500` |
| `controller.drl.mode` | DRL の学習（`train`）か評価（`test`）か | `train` |

使える道路網と需要のパターン，新しい道路網の足し方は [layout/README.md](layout/README.md)（[English](layout/README.en.md)）にあります。

## DRL の学習

`controller.type: drl`，`controller.drl.mode: train` で `main.py` を実行すると学習します。同じ設定でもう一度実行すると，続きから再開します。学習が終わったら `mode: test` にすると，学習したモデルで評価します。学習済みのモデルはこのリポジトリに含まれていません。

複数の道路網や流入量で順に学習するときは，学習計画を使います。書き方は [config/training/README.md](config/training/README.md) にあります。

```bash
uv run python -m training show config_1   # 計画の内容を見る
uv run python -m training run config_1    # 学習する
```

## 結果の図と表

```bash
uv run python -m analysis list               # 作れる図・表とレポートの一覧
uv run python -m analysis run single_7-4-1   # レポートを作る（Vissim の結果）
uv run python -m analysis --backend sumo run sumo_check   # SUMO の結果
```

実験結果は含まれていないので，先にレポートが対象とする条件で実験しておく必要があります。

## テスト

```bash
uv run pytest                        # Vissim も SUMO も不要
uv run --group sumo pytest -m sumo   # SUMO で実際に動かす
```

## ディレクトリ構成

| パス | 内容 |
| --- | --- |
| `main.py` | エントリポイント |
| `config/` | 実験の設定，学習計画，レポートの定義 |
| `layout/` | 道路網と交通需要 |
| `objects/controllers/` | 制御手法 |
| `objects/simulator/` | シミュレーターの起動と，Vissim・SUMO とのやりとり |
| `objects/network/`，`objects/measurements/` | 道路網の要素と計測器 |
| `training/` | DRL の学習計画を実行する仕組み |
| `analysis/` | 結果の集計と図の作成 |
| `libs/` | 共通の基盤 |
| `tests/` | テスト |

コードのコメントに出てくる `docs/design/`，`docs/todo/`，`docs/investigations/` は開発用の文書で，このリポジトリには含まれていません。
