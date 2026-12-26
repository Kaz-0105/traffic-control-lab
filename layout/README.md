# layout（道路網と交通需要）

シミュレーションに使う道路網（レイアウト）を置くディレクトリ。1 つのレイアウトが 1 つのディレクトリで，Vissim のネットワーク，それをコードから扱うための CSV，そこに流す交通需要のパターン（流入量・右左折率）からなる。

日本語 | [English](README.en.md)

道路網と需要は分けてある。同じ道路網に，流入量と右左折率のパターンを好きな組み合わせで流せる。

## 使い方

`config/config.yaml` の `experiment` に，レイアウトの**ディレクトリ名だけ**と，需要のパターンの ID を書く。

```yaml
experiment:
  layout: 9-4-1-short-branch   # layout/connected/9-4-1-short-branch/ が使われる
  inflow: balanced_800         # その中の demand/inflows/balanced_800.yaml
  turn_ratio: all_3            # その中の demand/turn_ratios/all_3.yaml
```

- コードは `layout/` 以下（`legacy/` を除く）から，名前が `layout` で `roads.csv` を持つディレクトリを探す（[libs/layout.py](../libs/layout.py)）。そのため，レイアウトの名前は `layout/` 全体で重ならないようにする。
- 結果は `data/performance_metrics/<レイアウト>/<右左折率>/<流入>/` に保存される。
- 好みに合う需要を探す・新しく作るときは，スキル `/demand`（.claude/skills/demand/）を使う。コマンドで見るときは次のとおり。

```bash
uv run python -m libs.demand list [--layout <レイアウト>]   # パターンの一覧（ID・要約・説明）
uv run python -m libs.demand show <レイアウト> <ID>         # 道路・交差点ごとの値に展開する
uv run python -m libs.demand check [<レイアウト>]           # 検査する（uv run pytest でも同じ検査をする）
```

## ディレクトリ構成

一番上の階層は，交差点どうしが道路でつながっているかで分ける。

```
layout/
├── README.md               このファイル
├── renames.yaml            古いレイアウト名 → 新しい名前と右左折率（下の「名前を変えたレイアウト」）
├── isolated/               独立した交差点（交差点どうしはつながっていない）。単一交差点の学習に使う
│   ├── 1-4-1/
│   ├── 7-4-1/
│   ├── 7-4-1-short-branch/
│   └── 7-4-3/
├── connected/              交差点どうしが道路でつながった道路網
│   ├── 9-4-1/
│   └── 9-4-1-short-branch/
└── legacy/                 旧形式。今のコードでは読めない（下の「旧形式のレイアウト」）
    ├── 1-4-2/
    └── …
```

1 つのレイアウトの中身:

```
9-4-1/
├── layout.yaml                       レイアウトの説明（交差点の数・道路数・道路 type・右折分岐の長さ）
├── vissim/                           Vissim のファイル（Vissim で編集し，手で書き換えない）
│   ├── network.inpx                  ネットワーク（道路・信号・車両の発生など）
│   ├── network.layx                  Vissim の画面レイアウト
│   ├── network.sig                   信号制御器の設定（network.inpx から参照される）
│   └── network.inp0                  Vissim が作るバックアップ
├── roads.csv                         道路（id, max_speed [km/h], type）。max_speed は希望速度の水準（simulation.traffic の幅を足す）
├── road_link_tags.csv                道路と Vissim のリンクの対応（type: main = 分岐前 / right = 右折分岐）
├── intersections.csv                 交差点（id, num_roads = 交差点につながる道路の数）
├── intersection_road_tags.csv        交差点と道路の対応（type: input / output，order_id: 交差点内での道路の順番）
├── epsilons.csv                      DRL の交差点ごとの探索率 ε（DRL のときだけ必要。1 行目が交差点 1）
└── demand/                           流す交通（需要のパターン）。1 ファイル = 1 パターンで，ファイル名が ID
    ├── inflows/                      流入量（道路ごと，台/時）
    │   ├── balanced_800.yaml
    │   └── …
    └── turn_ratios/                  右左折率（交差点・流入道路ごとのテンプレート）
        ├── all_3.yaml
        └── …
```

`layout.yaml` の値は，`uv run pytest` で道路網（CSV と `.inpx`）と合っていることを確かめている（[tests/unit/libs/test_layout_files.py](../tests/unit/libs/test_layout_files.py)）。

Vissim を動かすと，`vissim/` に `network_001.err` や `network.results/` が出力される。これらは git 管理外で，misc/clean/utils.py で消せる。

交差点の形ごとの現示は [config/meta/phases/](../config/meta/phases/)，右左折率のテンプレートは [config/meta/turn_ratio/](../config/meta/turn_ratio/) にあり，全レイアウトで共通。

## 需要のパターン

流入量も右左折率も，エピソードの始めにコードから Vissim に書き込む（`.inpx` に入っている値は使わない）。

### 流入量（`demand/inflows/<ID>.yaml`）

流入道路（Vissim の車両の発生がある道路）ごとの交通量 [台/時]。道路の番号は `roads.csv` の `id`。

```yaml
description: 各交差点で，向かい合う 2 本（流入道路の順番 1・3）が 900，残りの 2 本（2・4）が 500
default: 500   # roads に書かない流入道路はこの値（省略可）
roads:         # 道路の番号: 台/時（省略可）
  5: 900       # 交差点 1 の流入道路 1
  8: 900       # 交差点 1 の流入道路 3
```

`default` か `roads` で，すべての流入道路に値がなければならない。

### 右左折率（`demand/turn_ratios/<ID>.yaml`）

交差点・流入道路ごとに，右左折率テンプレート（下の表）の ID を決める。細かく書いたものが優先される（`roads` > `intersections` > `default`）。

```yaml
description: 直進が多い（1:3:1）が，中央の交差点 5 だけ右折が多い（1:1:3）
default: 3                  # 全交差点（省略可）
intersections: {5: 4}       # 交差点の番号: テンプレート ID（省略可）
roads: {5: {1: 1}}          # 交差点の番号: {流入道路の順番: テンプレート ID}（省略可）
```

十字路の右左折率テンプレート（[turn_ratio_4.csv](../config/meta/turn_ratio/turn_ratio_4.csv)。左折 : 直進 : 右折）:

| ID | 比 | 意味 |
| --- | --- | --- |
| 1 | 1 : 1 : 1 | 均等 |
| 2 | 3 : 1 : 1 | 左折が多い |
| 3 | 1 : 3 : 1 | 直進が多い |
| 4 | 1 : 1 : 3 | 右折が多い |
| 5 | 1 : 3 : 3 | 左折が少ない |
| 6 | 3 : 1 : 3 | 直進が少ない |
| 7 | 3 : 3 : 1 | 右折が少ない |
| 8〜10 | 1:0:0, 0:1:0, 0:0:1 | 左折だけ・直進だけ・右折だけ |
| 11 | 1 : 1 : 2 | |

### パターンの一覧

ID の付け方: 流入量は `balanced_<台/時>`（全道路が同じ），`main-minor`（主道路と従道路），`unbalanced_<番号>`（偏りあり。新しく作るものは中身がわかる名前でよい）。右左折率は `all_<テンプレート ID>`（全交差点が同じ），`per_intersection_<…>`（交差点ごとに違う）。

流入量:

| ID | 内容 | あるレイアウト |
| --- | --- | --- |
| `balanced_500`, `balanced_600`, `balanced_700`, `balanced_800` | 全流入道路が同じ交通量（数字が台/時） | すべて |
| `balanced_400` | 全流入道路が 400 | `7-4-3` |
| `main-minor` | 向かい合う 2 本（順番 1・3）が 900，残りの 2 本が 500（主道路と従道路） | 7 交差点，9 交差点 |
| `unbalanced` | 隣り合う 2 本（順番 1・2）が 900，残りの 2 本が 500 | 7 交差点 |
| `unbalanced_1` | 隣り合う 2 辺（順番 1・2）から 900，残りの 2 辺から 500 | 9 交差点 |
| `unbalanced_2` | 順番 1 の辺から 900，向かいの辺から 500，横の 2 辺から 700 | 9 交差点 |
| `unbalanced_3` | 順番 1 の辺から 900，向かいの辺から 500，横の 2 辺から 600 | 9 交差点 |
| `unbalanced_4` | 順番 1 の辺だけ 900，残りの 3 辺から 500 | 9 交差点 |
| `unbalanced_5` | 順番 1 の辺から 800，横の辺（2）から 700，残りの 2 辺から 600（偏りが小さい） | 9 交差点 |

右左折率:

| ID | 内容 | あるレイアウト |
| --- | --- | --- |
| `all_1`〜`all_7` | 全交差点でテンプレート 1〜7 | 9 交差点（`1-4-1` は `all_2` だけ） |
| `per_intersection_1-7` | 交差点 i にテンプレート i（7 つのテンプレートを 1 つずつ使う） | 7 交差点 |

「7 交差点」は `7-4-1`・`7-4-1-short-branch`・`7-4-3`，「9 交差点」は `9-4-1`・`9-4-1-short-branch`。正確な一覧は `uv run python -m libs.demand list` で見る。

## 命名規則

```
<交差点数>-<1 交差点あたりの道路数>-<道路 type>[-short-branch]
```

| 部分 | 意味 |
| --- | --- |
| 交差点数 | 道路網に含まれる交差点の数 |
| 道路数 | 3: 三差路，4: 十字路，5: 五差路 |
| 道路 type | `roads.csv` の `type`（下の表）。右折分岐がない道路網は type 3 |
| `-short-branch` | 右折分岐を短くした版（30 m。ふつうは 50 m） |

右左折率はレイアウトの名前に入れない（需要のパターンとして選ぶ）。

道路 type（車線の構成と進路の割り当て。SCOOT は十字路のみに対応）:

| type | 分岐前 | 分岐後 | 進路 |
| --- | --- | --- | --- |
| 1 | 1 車線 | 2 車線 | 左車線: 左折・直進，右車線: 右折 |
| 2 | 2 車線 | 3 車線 | 左車線: 左折・直進，中央車線: 直進，右車線: 右折 |
| 3 | 分岐なし | - | - |

## レイアウト一覧

使えるレイアウト。すべて十字路で，制限速度は 60 km/h。SUMO の列は，SUMO で回せるか（起動時に `.inpx` から変換する。[docs/operations/sumo.md](../docs/operations/sumo.md)）。

| レイアウト | 交差点 | つながり | 道路 | 道路 type | 右折分岐 | mpc / scoot / max_pressure | drl | SUMO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [1-4-1](isolated/1-4-1/) | 1 | 独立 | 8 | 1 | 50 m | ○ | ×（`epsilons.csv` なし） | ○ |
| [7-4-1](isolated/7-4-1/) | 7 | 独立 | 56 | 1 | 50 m | ○ | ○ | ○ |
| [7-4-1-short-branch](isolated/7-4-1-short-branch/) | 7 | 独立 | 56 | 1 | 30 m | ○ | ○ | ○ |
| [7-4-3](isolated/7-4-3/) | 7 | 独立 | 56 | 3 | なし | ○ | ○ | ×（同じフェーズで青の進路が交差する） |
| [9-4-1](connected/9-4-1/) | 9（3×3 の格子） | つながっている | 72 | 1 | 50 m | ○ | ○ | ○ |
| [9-4-1-short-branch](connected/9-4-1-short-branch/) | 9（3×3 の格子） | つながっている | 72 | 1 | 30 m | ○ | ○ | ○ |

## 名前を変えたレイアウト

以前は右左折率ごとにレイアウトをコピーしていた（`9-4-1-c-<ID>`）。右左折率をパターンとして選べるようにしたので，コピーは 1 つにまとめ，名前も変えた。古い名前と新しい名前の対応は [renames.yaml](renames.yaml) にある。`config.yaml` に古い名前を書くと，新しい名前を案内するエラーになる。

| 古い名前 | 新しい名前（`layout` / `turn_ratio`） |
| --- | --- |
| `1-4-1` | `1-4-1` / `all_2` |
| `7-4-1` | `7-4-1` / `per_intersection_1-7` |
| `7-4-1-sb` | `7-4-1-short-branch` / `per_intersection_1-7` |
| `7-4-1-nb` | `7-4-3` / `per_intersection_1-7`（道路 type が 3 なので，名前を type に合わせた） |
| `9-4-1-c-<ID>` | `9-4-1` / `all_<ID>` |
| `9-4-1-c-<ID>-sb` | `9-4-1-short-branch` / `all_<ID>` |

過去の結果（`data/performance_metrics/<古い名前>/<流入>/`，DRL の `session.csv`）は，次のコマンドで新しい名前と右左折率の段に移せる（[libs/result_migration.py](../libs/result_migration.py)）。

```bash
uv run python -m libs.result_migration           # 移す予定を表示する（何も変えない）
uv run python -m libs.result_migration --apply   # 移す（git で管理されている結果は --git も付けて git mv で移す）
```

## 旧形式のレイアウト（`legacy/`）

以前の形式のまま残しているもの。需要のパターン（`demand/`）と `layout.yaml` がなく，多くは `roads.csv` に `type` 列もない。コードは `legacy/` の下を探さないので，`layout` に指定すると「見つからない」エラーになる。使うときは，下の「レイアウトを追加するとき」のとおりに足りないものを作り，`isolated/` か `connected/` へ移す（`legacy/9-4-1` は今の `connected/9-4-1` と名前がぶつかるので，名前も変える）。

| レイアウト | 交差点 | 道路数 | 右左折率テンプレート | `roads.csv` の `type` |
| --- | --- | --- | --- | --- |
| [1-4-2](legacy/1-4-2/) | 1 | 4（十字路） | 1 | なし |
| [4-4-1](legacy/4-4-1/), [4-4-2](legacy/4-4-2/) | 4 | 4 | 1〜4 | なし |
| [9-3-1](legacy/9-3-1/) | 9 | 3（三差路） | 1〜3 | なし |
| [9-4-1](legacy/9-4-1/) | 9 | 4 | 1〜7 | あり |
| [9-4-2](legacy/9-4-2/) | 9 | 4 | 1〜3, 5〜7, 11 | あり |
| [9-5-1](legacy/9-5-1/) | 9 | 5（五差路） | [turn_ratio_5.csv](../config/meta/turn_ratio/turn_ratio_5.csv) の 1〜3, 6, 7, 9, 10, 14, 15 | なし |
| [16-4-1](legacy/16-4-1/), [16-4-2](legacy/16-4-2/) | 16 | 4 | 1 | なし |
| [20-4-1](legacy/20-4-1/) | 20 | 4 | 1 | なし |
| [20-4-2](legacy/20-4-2/) | 20 | 4 | 3 | なし |

`9-5-1` の `network.inpx` は，`network.sig` のほかに存在しない `5_fork_network1.sig` も参照している。

## レイアウトを追加するとき

1. 交差点どうしが道路でつながっていれば `connected/`，いなければ `isolated/` の下に，命名規則に沿った名前のディレクトリを作る。名前は `layout/` 全体で重ならないようにする。右左折率を変えるためにレイアウトをコピーしない（需要のパターンを足す）。
2. Vissim のファイルを `vissim/` に，CSV をその上に置く（上の「1 つのレイアウトの中身」）。
3. `layout.yaml` を書く（今あるものにならう）。
4. `demand/inflows/` と `demand/turn_ratios/` にパターンを 1 つ以上置く（スキル `/demand` で作れる）。`uv run python -m libs.demand check <レイアウト名>` と `uv run pytest` が通ることを確かめる。
5. このファイルの「レイアウト一覧」と「パターンの一覧」に足す。
6. `uv run --group sumo python -m objects.simulator.backends.sumo.conversion <レイアウト名>` で SUMO に変換できるかを確かめ，一覧の SUMO の列に書く。
