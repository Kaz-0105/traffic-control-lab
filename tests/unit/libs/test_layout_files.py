"""リポジトリの layout/ の中身の検査。

- レイアウトは isolated/（独立した交差点）か connected/（つながった道路網）に置き，layout.yaml の中身が道路網と合う
- 需要のパターン（demand/inflows/，demand/turn_ratios/）がすべて正しい
- layout/renames.yaml の行き先（新しいレイアウトと右左折率のパターン）がある
"""
from pathlib import Path

import pandas as pd
import pytest
import yaml

from libs.demand import (
    INFLOWS,
    TURN_RATIOS,
    checkInflows,
    checkTurnRatios,
    listPatternIds,
    loadPattern,
    loadTemplateIds,
    readLayoutTopology,
)
from libs.layout import LEGACY_DIR_NAME, findLayoutDirPath, loadLayoutRenames

ROOT_DIR_PATH = Path(__file__).resolve().parents[3]
LAYOUT_ROOT_DIR_PATH = ROOT_DIR_PATH / 'layout'
GROUPS = {'isolated': False, 'connected': True}   # グループ -> 交差点どうしがつながっているか
LAYOUT_YAML_KEYS = {'description', 'connected', 'intersections', 'roads_per_intersection', 'road_type', 'right_turn_branch_m'}

LAYOUT_DIR_PATHS = sorted(
    path.parent for path in LAYOUT_ROOT_DIR_PATH.rglob('roads.csv')
    if LEGACY_DIR_NAME not in path.relative_to(LAYOUT_ROOT_DIR_PATH).parts
)


def _id(path):
    return path.name


def _readLayoutYaml(layout_dir_path):
    with open(layout_dir_path / 'layout.yaml', encoding='utf-8') as f:
        return yaml.safe_load(f)


def test_layouts_exist():
    assert len(LAYOUT_DIR_PATHS) >= 6


@pytest.mark.parametrize('layout_dir_path', LAYOUT_DIR_PATHS, ids=_id)
def test_layout_is_in_group_dir(layout_dir_path):
    assert layout_dir_path.parent.parent == LAYOUT_ROOT_DIR_PATH
    assert layout_dir_path.parent.name in GROUPS


@pytest.mark.parametrize('layout_dir_path', LAYOUT_DIR_PATHS, ids=_id)
def test_layout_yaml_matches_network(layout_dir_path):
    info = _readLayoutYaml(layout_dir_path)
    assert set(info) == LAYOUT_YAML_KEYS
    assert isinstance(info['description'], str) and info['description'].strip()

    topology = readLayoutTopology(layout_dir_path)
    assert info['connected'] is topology.connected
    assert GROUPS[layout_dir_path.parent.name] is topology.connected

    intersections = pd.read_csv(layout_dir_path / 'intersections.csv', index_col=False, encoding='utf-8-sig')
    roads = pd.read_csv(layout_dir_path / 'roads.csv', index_col=False, encoding='utf-8-sig')
    road_link_tags = pd.read_csv(layout_dir_path / 'road_link_tags.csv', index_col=False, encoding='utf-8-sig')
    assert info['intersections'] == len(intersections)
    assert {info['roads_per_intersection']} == set(intersections['num_roads'])
    assert {info['road_type']} == set(roads['type'])
    has_branch = (road_link_tags['type'] == 'right').any()
    assert (info['right_turn_branch_m'] is not None) is bool(has_branch)


@pytest.mark.parametrize('layout_dir_path', LAYOUT_DIR_PATHS, ids=_id)
def test_demand_patterns_are_valid(layout_dir_path):
    topology = readLayoutTopology(layout_dir_path)
    template_ids = loadTemplateIds(ROOT_DIR_PATH)

    inflow_ids = listPatternIds(layout_dir_path, INFLOWS)
    turn_ratio_ids = listPatternIds(layout_dir_path, TURN_RATIOS)
    assert inflow_ids and turn_ratio_ids
    for pattern_id in inflow_ids:
        assert checkInflows(loadPattern(layout_dir_path, INFLOWS, pattern_id), topology.entry_road_ids) == [], pattern_id
    for pattern_id in turn_ratio_ids:
        errors = checkTurnRatios(loadPattern(layout_dir_path, TURN_RATIOS, pattern_id), topology.input_road_orders, template_ids)
        assert errors == [], pattern_id


@pytest.mark.parametrize('layout_dir_path', LAYOUT_DIR_PATHS, ids=_id)
def test_no_old_demand_files(layout_dir_path):
    # 需要は demand/ に置く（古い link_input_tags/ と intersection_turn_ratio_tags.csv は使わない）
    assert not (layout_dir_path / 'link_input_tags').exists()
    assert not (layout_dir_path / 'intersection_turn_ratio_tags.csv').exists()


def test_renames_point_to_existing_layouts_and_patterns():
    renames = loadLayoutRenames(LAYOUT_ROOT_DIR_PATH)
    assert renames
    for old_name, rename in renames.items():
        assert set(rename) == {'layout', 'turn_ratio'}, old_name
        layout_dir_path = findLayoutDirPath(LAYOUT_ROOT_DIR_PATH, rename['layout'])
        assert rename['turn_ratio'] in listPatternIds(layout_dir_path, TURN_RATIOS), old_name
