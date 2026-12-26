# Layouts (road networks and traffic demand)

This directory contains the road networks (layouts) used by the simulator. Each layout has its own directory. It holds a Vissim network, CSV files that let the code work with it, and the traffic demand patterns (inflows and turn ratios) that can run on it.

Road networks and demand are kept separate. Any combination of an inflow pattern and a turn-ratio pattern can run on the same network.

[日本語](README.md) | English

## Usage

In `experiment` in [config/config.yaml](../config/config.yaml), set only the layout **directory name** and the IDs of the demand patterns.

```yaml
experiment:
  layout: 9-4-1-short-branch   # uses layout/connected/9-4-1-short-branch/
  inflow: balanced_800         # uses demand/inflows/balanced_800.yaml in that layout
  turn_ratio: all_3            # uses demand/turn_ratios/all_3.yaml in that layout
```

- The code searches `layout/` (except `legacy/`) for a directory named `layout` that contains `roads.csv` ([libs/layout.py](../libs/layout.py)). Layout names must be unique across `layout/`.
- Results are saved under `data/performance_metrics/<layout>/<turn_ratio>/<inflow>/`.
- To find a demand pattern that fits, or to create a new one, use the `/demand` skill (.claude/skills/demand/). The same information is available from these commands:

```bash
uv run python -m libs.demand list [--layout <layout>]   # list patterns (ID, summary, description)
uv run python -m libs.demand show <layout> <ID>         # expand one pattern into values per road / intersection
uv run python -m libs.demand check [<layout>]           # validate patterns (uv run pytest runs the same check)
```

## Directory structure

The top level separates layouts by whether their intersections are connected by roads.

```
layout/
├── README.md               Japanese version of this file
├── renames.yaml            old layout name -> new name and turn ratio (see "Renamed layouts")
├── isolated/               independent intersections (not connected to each other); used for single-intersection training
│   ├── 1-4-1/
│   ├── 7-4-1/
│   ├── 7-4-1-short-branch/
│   └── 7-4-3/
├── connected/              networks whose intersections are connected by roads
│   ├── 9-4-1/
│   └── 9-4-1-short-branch/
└── legacy/                 old format; the current code cannot read it (see "Legacy layouts")
    ├── 1-4-2/
    └── …
```

Contents of one layout:

```
9-4-1/
├── layout.yaml                       description (number of intersections, roads per intersection, road type, right-turn branch length)
├── vissim/                           Vissim files (edit in Vissim, not by hand)
│   ├── network.inpx                  network (roads, signals, vehicle inputs, ...)
│   ├── network.layx                  Vissim window layout
│   ├── network.sig                   signal controller settings (referenced by network.inpx)
│   └── network.inp0                  backup created by Vissim
├── roads.csv                         roads (id, max_speed [km/h], type)
├── road_link_tags.csv                road to Vissim link mapping (type: main = before the branch / right = right-turn branch)
├── intersections.csv                 intersections (id, num_roads = number of roads at the intersection)
├── intersection_road_tags.csv        intersection to road mapping (type: input / output, order_id: order of the road at the intersection)
├── epsilons.csv                      DRL exploration rate ε per intersection (needed only for DRL; row 1 is intersection 1)
└── demand/                           traffic to run (demand patterns). One file per pattern; the file name is its ID
    ├── inflows/                      inflow volume per road [veh/h]
    │   ├── balanced_800.yaml
    │   └── …
    └── turn_ratios/                  turn-ratio template per intersection / input road
        ├── all_3.yaml
        └── …
```

`uv run pytest` checks that the values in `layout.yaml` match the network (the CSV files and `.inpx`) ([tests/unit/libs/test_layout_files.py](../tests/unit/libs/test_layout_files.py)).

Running Vissim writes `network_001.err` and `network.results/` to `vissim/`. They are not tracked by git and can be removed with misc/clean/utils.py.

Signal phases per intersection shape are in [config/meta/phases/](../config/meta/phases/), and turn-ratio templates are in [config/meta/turn_ratio/](../config/meta/turn_ratio/). Both are shared by all layouts.

## Demand patterns

The code writes both inflows and turn ratios to Vissim at the start of each episode. The values stored in `.inpx` are not used.

### Inflows (`demand/inflows/<ID>.yaml`)

Volume [veh/h] for each entry road (a road with a Vissim vehicle input). Road numbers are the `id` in `roads.csv`.

```yaml
description: at each intersection, the two opposite roads (input orders 1 and 3) get 900 and the other two (2 and 4) get 500
default: 500   # value for entry roads not listed in roads (optional)
roads:         # road number: veh/h (optional)
  5: 900       # intersection 1, input road 1
  8: 900       # intersection 1, input road 3
```

Every entry road must get a value from either `default` or `roads`.

### Turn ratios (`demand/turn_ratios/<ID>.yaml`)

Chooses a turn-ratio template ID (table below) for each intersection and input road. More specific entries take precedence (`roads` > `intersections` > `default`).

```yaml
description: mostly through traffic (1:3:1), but many right turns (1:1:3) at the central intersection 5
default: 3                  # all intersections (optional)
intersections: {5: 4}       # intersection number: template ID (optional)
roads: {5: {1: 1}}          # intersection number: {input road order: template ID} (optional)
```

Turn-ratio templates for four-way intersections ([turn_ratio_4.csv](../config/meta/turn_ratio/turn_ratio_4.csv); left : through : right):

| ID | Ratio | Meaning |
| --- | --- | --- |
| 1 | 1 : 1 : 1 | equal |
| 2 | 3 : 1 : 1 | many left turns |
| 3 | 1 : 3 : 1 | many through movements |
| 4 | 1 : 1 : 3 | many right turns |
| 5 | 1 : 3 : 3 | few left turns |
| 6 | 3 : 1 : 3 | few through movements |
| 7 | 3 : 3 : 1 | few right turns |
| 8–10 | 1:0:0, 0:1:0, 0:0:1 | left only, through only, right only |
| 11 | 1 : 1 : 2 | |

### Pattern list

Naming: inflows use `balanced_<veh/h>` (same on every road), `main-minor` (major and minor roads), and `unbalanced_<number>` (uneven; new patterns may use a descriptive name instead). Turn ratios use `all_<template ID>` (same at every intersection) and `per_intersection_<...>` (different per intersection).

Inflows:

| ID | Contents | Layouts |
| --- | --- | --- |
| `balanced_500`, `balanced_600`, `balanced_700`, `balanced_800` | the same volume on every entry road (the number is veh/h) | all |
| `balanced_400` | 400 on every entry road | `7-4-3` |
| `main-minor` | two opposite roads (orders 1 and 3) get 900, the other two get 500 (major and minor roads) | 7 intersections, 9 intersections |
| `unbalanced` | two adjacent roads (orders 1 and 2) get 900, the other two get 500 | 7 intersections |
| `unbalanced_1` | 900 from two adjacent sides (orders 1 and 2), 500 from the other two | 9 intersections |
| `unbalanced_2` | 900 from side 1, 500 from the opposite side, 700 from the two lateral sides | 9 intersections |
| `unbalanced_3` | 900 from side 1, 500 from the opposite side, 600 from the two lateral sides | 9 intersections |
| `unbalanced_4` | 900 from side 1 only, 500 from the other three | 9 intersections |
| `unbalanced_5` | 800 from side 1, 700 from side 2, 600 from the other two (small imbalance) | 9 intersections |

Turn ratios:

| ID | Contents | Layouts |
| --- | --- | --- |
| `all_1` to `all_7` | template 1 to 7 at every intersection | 9 intersections (`1-4-1` has only `all_2`) |
| `per_intersection_1-7` | template i at intersection i (each of the seven templates once) | 7 intersections |

"7 intersections" means `7-4-1`, `7-4-1-short-branch` and `7-4-3`; "9 intersections" means `9-4-1` and `9-4-1-short-branch`. For the exact list, run `uv run python -m libs.demand list`.

## Naming convention

```
<number of intersections>-<roads per intersection>-<road type>[-short-branch]
```

| Part | Meaning |
| --- | --- |
| Number of intersections | number of intersections in the network |
| Roads per intersection | 3: three-way, 4: four-way, 5: five-way |
| Road type | `type` in `roads.csv` (table below). Networks without right-turn branches use type 3 |
| `-short-branch` | version with a shorter right-turn branch (30 m; normally 50 m) |

Turn ratios are not part of the layout name; they are chosen as a demand pattern.

Road types (lane layout and lane use; SCOOT supports only four-way intersections):

| type | Before branch | After branch | Lane use |
| --- | --- | --- | --- |
| 1 | 1 lane | 2 lanes | left lane: left/through, right lane: right |
| 2 | 2 lanes | 3 lanes | left lane: left/through, center lane: through, right lane: right |
| 3 | no branch | - | - |

## Layout list

Available layouts. All use four-way intersections with a speed limit of 60 km/h. The SUMO column shows whether the layout runs in SUMO (converted from `.inpx` at startup; see [docs/operations/sumo.md](../docs/operations/sumo.md)).

| Layout | Intersections | Connection | Roads | Road type | Right-turn branch | mpc / scoot / max_pressure | drl | SUMO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [1-4-1](isolated/1-4-1/) | 1 | isolated | 8 | 1 | 50 m | yes | no (no `epsilons.csv`) | yes |
| [7-4-1](isolated/7-4-1/) | 7 | isolated | 56 | 1 | 50 m | yes | yes | yes |
| [7-4-1-short-branch](isolated/7-4-1-short-branch/) | 7 | isolated | 56 | 1 | 30 m | yes | yes | yes |
| [7-4-3](isolated/7-4-3/) | 7 | isolated | 56 | 3 | none | yes | yes | no (crossing green movements in the same phase) |
| [9-4-1](connected/9-4-1/) | 9 (3×3 grid) | connected | 72 | 1 | 50 m | yes | yes | yes |
| [9-4-1-short-branch](connected/9-4-1-short-branch/) | 9 (3×3 grid) | connected | 72 | 1 | 30 m | yes | yes | yes |

## Renamed layouts

Layouts used to be copied once per turn ratio (`9-4-1-c-<ID>`). Now that the turn ratio is chosen as a pattern, the copies were merged and renamed. [renames.yaml](renames.yaml) maps old names to new ones. Using an old name in `config.yaml` raises an error that shows the new name.

| Old name | New name (`layout` / `turn_ratio`) |
| --- | --- |
| `1-4-1` | `1-4-1` / `all_2` |
| `7-4-1` | `7-4-1` / `per_intersection_1-7` |
| `7-4-1-sb` | `7-4-1-short-branch` / `per_intersection_1-7` |
| `7-4-1-nb` | `7-4-3` / `per_intersection_1-7` (renamed to match its road type 3) |
| `9-4-1-c-<ID>` | `9-4-1` / `all_<ID>` |
| `9-4-1-c-<ID>-sb` | `9-4-1-short-branch` / `all_<ID>` |

Past results (`data/performance_metrics/<old name>/<inflow>/` and DRL `session.csv` files) can be moved to the new name and turn-ratio level with this command ([libs/result_migration.py](../libs/result_migration.py)):

```bash
uv run python -m libs.result_migration           # show what would be moved (changes nothing)
uv run python -m libs.result_migration --apply   # move (add --git to move git-tracked results with git mv)
```

## Legacy layouts (`legacy/`)

These layouts are kept in an older format. They have no demand patterns (`demand/`) or `layout.yaml`, and most do not have a `type` column in `roads.csv`. The code does not search `legacy/`, so using one as `layout` raises a "not found" error. To use one, create the missing files as described in "Adding a layout" and move it to `isolated/` or `connected/` (`legacy/9-4-1` must also be renamed because it clashes with the current `connected/9-4-1`).

| Layout | Intersections | Roads per intersection | Turn-ratio templates | `type` in `roads.csv` |
| --- | --- | --- | --- | --- |
| [1-4-2](legacy/1-4-2/) | 1 | 4 (four-way) | 1 | no |
| [4-4-1](legacy/4-4-1/), [4-4-2](legacy/4-4-2/) | 4 | 4 | 1–4 | no |
| [9-3-1](legacy/9-3-1/) | 9 | 3 (three-way) | 1–3 | no |
| [9-4-1](legacy/9-4-1/) | 9 | 4 | 1–7 | yes |
| [9-4-2](legacy/9-4-2/) | 9 | 4 | 1–3, 5–7, 11 | yes |
| [9-5-1](legacy/9-5-1/) | 9 | 5 (five-way) | 1–3, 6, 7, 9, 10, 14, 15 in [turn_ratio_5.csv](../config/meta/turn_ratio/turn_ratio_5.csv) | no |
| [16-4-1](legacy/16-4-1/), [16-4-2](legacy/16-4-2/) | 16 | 4 | 1 | no |
| [20-4-1](legacy/20-4-1/) | 20 | 4 | 1 | no |
| [20-4-2](legacy/20-4-2/) | 20 | 4 | 3 | no |

The `network.inpx` of `9-5-1` references a nonexistent `5_fork_network1.sig` in addition to `network.sig`.

## Adding a layout

1. Create a directory named by the naming convention under `connected/` if its intersections are connected by roads, or under `isolated/` otherwise. Keep the name unique across `layout/`. Do not copy a layout to change its turn ratios; add a demand pattern instead.
2. Put the Vissim files in `vissim/` and the CSV files next to it (see "Contents of one layout").
3. Write `layout.yaml`, following the existing ones.
4. Put at least one pattern in each of `demand/inflows/` and `demand/turn_ratios/` (the `/demand` skill can create them). Make sure `uv run python -m libs.demand check <layout>` and `uv run pytest` pass.
5. Add the layout to "Layout list" and its patterns to "Pattern list" in this file and in [README.md](README.md).
6. Check that `uv run --group sumo python -m objects.simulator.backends.sumo.conversion <layout>` converts it to SUMO, and fill in the SUMO column.
