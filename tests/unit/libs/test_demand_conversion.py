"""レイアウトの需要を新しい形（demand/ の YAML）に移しても，Vissim に渡す値が変わらないことのテスト。

古いレイアウト名ごとに，古い形（link_input_tags/ と intersection_turn_ratio_tags.csv）から展開した
道路ごとの流入量と交差点・流入道路ごとのテンプレート ID を snapshot
（tests/fixtures/snapshots/unit/libs/test_demand_conversion/<古いレイアウト名>.json）に保存してある
（古い形のファイルは消したので，snapshot は作り直さない）。
layout/renames.yaml に従って新しいレイアウトとパターンから展開した値が，それと一致することを確かめる。
"""
from pathlib import Path

import pytest
import yaml

from libs.demand import (
    INFLOWS,
    TURN_RATIOS,
    expandInflows,
    expandTurnRatios,
    loadPattern,
    loadTemplateIds,
    readLayoutTopology,
)
from libs.layout import findLayoutDirPath

ROOT_DIR_PATH = Path(__file__).resolve().parents[3]
LAYOUT_ROOT_DIR_PATH = ROOT_DIR_PATH / 'layout'
RENAMES_PATH = LAYOUT_ROOT_DIR_PATH / 'renames.yaml'
RENAMES = yaml.safe_load(RENAMES_PATH.read_text(encoding='utf-8')) if RENAMES_PATH.exists() else {}
MISSING_RENAMES = '(layout/renames.yaml がない)'

@pytest.mark.parametrize('old_name', sorted(RENAMES) or [MISSING_RENAMES])
def test_new_format_matches_old(old_name, snapshot):
    assert old_name in RENAMES, MISSING_RENAMES
    rename = RENAMES[old_name]
    layout_dir_path = findLayoutDirPath(LAYOUT_ROOT_DIR_PATH, rename['layout'])
    topology = readLayoutTopology(layout_dir_path)
    template_ids = loadTemplateIds(ROOT_DIR_PATH)

    expected_inflow_names = sorted(
        path.stem for path in (layout_dir_path / 'demand' / INFLOWS).glob('*.yaml')
    )
    inflows = {
        name: {
            f'road_{road_id}': volume
            for road_id, volume in expandInflows(loadPattern(layout_dir_path, INFLOWS, name), topology.entry_road_ids).items()
        }
        for name in expected_inflow_names
    }
    turn_ratios = {
        f'{intersection_id}-{order}': template_id
        for (intersection_id, order), template_id in expandTurnRatios(
            loadPattern(layout_dir_path, TURN_RATIOS, rename['turn_ratio']), topology.input_road_orders, template_ids,
        ).items()
    }

    snapshot.assert_match(old_name, {'inflows': inflows, 'turn_ratios': turn_ratios})
