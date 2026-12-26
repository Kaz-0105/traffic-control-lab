"""`libs.demand` のテスト。需要のパターン（流入量・右左折率の YAML）を読み，道路・交差点ごとの値に展開して検査する。"""
from pathlib import Path

import pandas as pd
import pytest

from libs.demand import (
    INFLOWS,
    TURN_RATIOS,
    DemandPatternError,
    checkInflows,
    checkTurnRatios,
    expandInflows,
    expandTurnRatios,
    layoutTopology,
    listPatternIds,
    loadPattern,
    loadTemplateIds,
    readLayoutTopology,
    resolveDemand,
)
from libs.layout import findLayoutDirPath

ENTRY_ROAD_IDS = [1, 4, 5, 8]
# 交差点の番号 -> 流入道路の順番
INPUT_ROAD_ORDERS = {1: [1, 2, 3, 4], 2: [1, 2, 3, 4]}
# 道路数 -> 使えるテンプレート ID
TEMPLATE_IDS = {3: {1, 2}, 4: {1, 2, 3}}


# ---------------------------------------------------------------- 流入量

def test_inflows_default_applies_to_all_entry_roads():
    pattern = {'description': '全部 800', 'default': 800}

    assert expandInflows(pattern, ENTRY_ROAD_IDS) == {1: 800, 4: 800, 5: 800, 8: 800}


def test_inflows_roads_override_default():
    pattern = {'description': '一部だけ違う', 'default': 700, 'roads': {1: 900, 5: 500}}

    assert expandInflows(pattern, ENTRY_ROAD_IDS) == {1: 900, 4: 700, 5: 500, 8: 700}


def test_inflows_roads_only():
    pattern = {'description': '全部書く', 'roads': {1: 1, 4: 2, 5: 3, 8: 4}}

    assert expandInflows(pattern, ENTRY_ROAD_IDS) == {1: 1, 4: 2, 5: 3, 8: 4}


def test_inflows_missing_road_is_error():
    pattern = {'description': '足りない', 'roads': {1: 900}}

    errors = checkInflows(pattern, ENTRY_ROAD_IDS)

    assert any('4' in error and '5' in error and '8' in error for error in errors)
    with pytest.raises(DemandPatternError):
        expandInflows(pattern, ENTRY_ROAD_IDS)


def test_inflows_non_entry_road_is_error():
    pattern = {'description': '流入道路でない', 'default': 800, 'roads': {2: 900}}

    assert any('2' in error for error in checkInflows(pattern, ENTRY_ROAD_IDS))


@pytest.mark.parametrize('pattern', [
    {'default': 800},                                         # description がない
    {'description': '', 'default': 800},                      # description が空
    {'description': 'x', 'default': -1},                      # 負の流入量
    {'description': 'x', 'default': 'many'},                  # 数でない
    {'description': 'x', 'default': 800, 'road': {1: 900}},   # 知らないキー（roads の書き間違い）
])
def test_inflows_invalid_pattern_is_error(pattern):
    assert checkInflows(pattern, ENTRY_ROAD_IDS) != []


def test_valid_inflows_has_no_error():
    assert checkInflows({'description': 'x', 'default': 800}, ENTRY_ROAD_IDS) == []


# ---------------------------------------------------------------- 右左折率

def test_turn_ratios_default_applies_to_all_input_roads():
    pattern = {'description': '全部 3', 'default': 3}

    expanded = expandTurnRatios(pattern, INPUT_ROAD_ORDERS, TEMPLATE_IDS)

    assert expanded == {(i, order): 3 for i in (1, 2) for order in (1, 2, 3, 4)}


def test_turn_ratios_roads_override_intersections_override_default():
    pattern = {
        'description': '上書き',
        'default': 1,
        'intersections': {2: 2},
        'roads': {2: {3: 3}},
    }

    expanded = expandTurnRatios(pattern, INPUT_ROAD_ORDERS, TEMPLATE_IDS)

    assert expanded[(1, 1)] == 1
    assert expanded[(2, 1)] == 2
    assert expanded[(2, 3)] == 3


def test_turn_ratios_missing_value_is_error():
    pattern = {'description': '交差点 2 がない', 'intersections': {1: 1}}

    assert any('2' in error for error in checkTurnRatios(pattern, INPUT_ROAD_ORDERS, TEMPLATE_IDS))
    with pytest.raises(DemandPatternError):
        expandTurnRatios(pattern, INPUT_ROAD_ORDERS, TEMPLATE_IDS)


def test_turn_ratios_unknown_template_is_error():
    pattern = {'description': 'テンプレート 9 はない', 'default': 9}

    assert any('9' in error for error in checkTurnRatios(pattern, INPUT_ROAD_ORDERS, TEMPLATE_IDS))


def test_turn_ratios_template_checked_for_num_roads():
    # 三差路の交差点には，十字路にしかないテンプレート 3 は使えない
    pattern = {'description': 'x', 'default': 3}

    assert checkTurnRatios(pattern, {1: [1, 2, 3]}, TEMPLATE_IDS) != []


@pytest.mark.parametrize('pattern', [
    {'description': 'x', 'default': 1, 'intersections': {3: 1}},   # ない交差点
    {'description': 'x', 'default': 1, 'roads': {1: {5: 1}}},      # ない流入道路の順番
    {'description': 'x', 'default': 1, 'intersection': {1: 1}},    # 知らないキー
    {'default': 1},                                                # description がない
])
def test_turn_ratios_invalid_pattern_is_error(pattern):
    assert checkTurnRatios(pattern, INPUT_ROAD_ORDERS, TEMPLATE_IDS) != []


# ---------------------------------------------------------------- ファイル

def write_pattern(layout_dir_path, kind, pattern_id, text):
    path = layout_dir_path / 'demand' / kind / f'{pattern_id}.yaml'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')


def test_load_pattern_reads_yaml(tmp_path):
    write_pattern(tmp_path, INFLOWS, 'balanced_800', 'description: 全部 800\ndefault: 800\nroads:\n  1: 900\n')

    assert loadPattern(tmp_path, INFLOWS, 'balanced_800') == {
        'description': '全部 800', 'default': 800, 'roads': {1: 900},
    }


def test_list_pattern_ids_is_sorted(tmp_path):
    write_pattern(tmp_path, TURN_RATIOS, 'all_3', 'description: x\ndefault: 3\n')
    write_pattern(tmp_path, TURN_RATIOS, 'all_1', 'description: x\ndefault: 1\n')

    assert listPatternIds(tmp_path, TURN_RATIOS) == ['all_1', 'all_3']
    assert listPatternIds(tmp_path, INFLOWS) == []


def test_load_missing_pattern_lists_available_ids(tmp_path):
    write_pattern(tmp_path, TURN_RATIOS, 'all_1', 'description: x\ndefault: 1\n')
    write_pattern(tmp_path, TURN_RATIOS, 'all_2', 'description: x\ndefault: 2\n')

    with pytest.raises(DemandPatternError, match='all_1, all_2'):
        loadPattern(tmp_path, TURN_RATIOS, 'all_9')


def test_unknown_kind_is_error(tmp_path):
    with pytest.raises(ValueError):
        listPatternIds(tmp_path, 'inflow')


# ---------------------------------------------------------------- レイアウトの形（流入道路・つながり）

ROOT_DIR_PATH = Path(__file__).resolve().parents[3]


def make_tables(*, connector_to_input):
    """交差点 2 つ（三差路でなく，簡単のため流入 1・流出 1 の道路だけ）。

    道路 1 → 交差点 1 → 道路 2 →（コネクター 100）→ 道路 3 → 交差点 2 → 道路 4
    connector_to_input が False なら，コネクターは道路 2 の先へ行かない（独立した交差点）。
    """
    road_link_tags = pd.DataFrame([
        {'road_id': 1, 'link_id': 11, 'type': 'main'},
        {'road_id': 1, 'link_id': 12, 'type': 'right'},
        {'road_id': 2, 'link_id': 21, 'type': 'main'},
        {'road_id': 3, 'link_id': 31, 'type': 'main'},
        {'road_id': 4, 'link_id': 41, 'type': 'main'},
    ])
    intersection_road_tags = pd.DataFrame([
        {'intersection_id': 1, 'road_id': 1, 'type': 'input', 'order_id': 1},
        {'intersection_id': 1, 'road_id': 2, 'type': 'output', 'order_id': 1},
        {'intersection_id': 2, 'road_id': 3, 'type': 'input', 'order_id': 1},
        {'intersection_id': 2, 'road_id': 4, 'type': 'output', 'order_id': 1},
    ])
    links = [
        {'no': 11, 'from_link': None, 'to_link': None},
        {'no': 12, 'from_link': None, 'to_link': None},
        {'no': 21, 'from_link': None, 'to_link': None},
        {'no': 31, 'from_link': None, 'to_link': None},
        {'no': 41, 'from_link': None, 'to_link': None},
        {'no': 10001, 'from_link': 11, 'to_link': 12},   # 道路の中のコネクター（つながりではない）
    ]
    vehicle_inputs = [{'no': 1, 'link': 11}]
    if connector_to_input:
        links.append({'no': 100, 'from_link': 21, 'to_link': 31})
    else:
        vehicle_inputs.append({'no': 2, 'link': 31})
    return road_link_tags, intersection_road_tags, {'links': links, 'vehicle_inputs': vehicle_inputs}


def test_topology_of_connected_layout():
    topology = layoutTopology(*make_tables(connector_to_input=True))

    assert topology.entry_road_ids == [1]
    assert topology.input_road_orders == {1: [1], 2: [1]}
    assert topology.road_connections == [(2, 3)]
    assert topology.connected is True


def test_topology_of_layout_with_single_road_between_intersections():
    """道路 1 → 交差点 1 → 道路 2 → 交差点 2 → 道路 3 → 交差点 3 → 道路 4（道路 2・3 は流入と流出を兼ねる）"""
    road_link_tags = pd.DataFrame(
        [{'road_id': i, 'link_id': 10 * i + 1, 'type': 'main'} for i in range(1, 5)]
        + [{'road_id': 2, 'link_id': 22, 'type': 'right'}]
    )
    intersection_road_tags = pd.DataFrame([
        {'intersection_id': i, 'road_id': i + offset, 'type': road_type, 'order_id': 1}
        for i in range(1, 4) for offset, road_type in enumerate(['input', 'output'])
    ])
    links = [{'no': no, 'from_link': None, 'to_link': None} for no in (11, 21, 22, 31, 41)] + [
        {'no': 100, 'from_link': 11, 'to_link': 21},
        {'no': 101, 'from_link': 21, 'to_link': 22},   # 道路 2 の右折分岐
        {'no': 102, 'from_link': 21, 'to_link': 31},   # 交差点の中のコネクター（道路のつながりではない）
        {'no': 103, 'from_link': 31, 'to_link': 41},
    ]

    topology = layoutTopology(road_link_tags, intersection_road_tags, {'links': links, 'vehicle_inputs': [{'no': 1, 'link': 11}]})

    assert topology.entry_road_ids == [1]
    assert topology.road_connections == [(2, 2), (3, 3)]
    assert topology.connected is True


def test_topology_of_isolated_layout():
    topology = layoutTopology(*make_tables(connector_to_input=False))

    assert topology.entry_road_ids == [1, 3]
    assert topology.road_connections == []
    assert topology.connected is False


def test_vehicle_input_on_non_main_link_is_error():
    road_link_tags, intersection_road_tags, inpx = make_tables(connector_to_input=True)
    inpx['vehicle_inputs'].append({'no': 3, 'link': 12})

    with pytest.raises(DemandPatternError, match='12'):
        layoutTopology(road_link_tags, intersection_road_tags, inpx)


def test_load_template_ids_from_meta():
    template_ids = loadTemplateIds(ROOT_DIR_PATH)

    assert template_ids[4] >= {1, 2, 3, 4, 5, 6, 7}
    assert 3 in template_ids


@pytest.mark.parametrize('layout_name, connected, num_entry_roads', [
    ('7-4-1', False, 28),
    ('9-4-1', True, 12),
])
def test_read_topology_of_real_layout(layout_name, connected, num_entry_roads):
    topology = readLayoutTopology(findLayoutDirPath(ROOT_DIR_PATH / 'layout', layout_name))

    assert topology.connected is connected
    assert len(topology.entry_road_ids) == num_entry_roads


# ---------------------------------------------------------------- レイアウトとパターンの ID から展開する

def test_resolve_demand_of_real_layout():
    layout_dir_path = findLayoutDirPath(ROOT_DIR_PATH / 'layout', '7-4-1')

    inflow_volumes, turn_ratio_templates = resolveDemand(layout_dir_path, ROOT_DIR_PATH, 'main-minor', 'per_intersection_1-7')

    assert len(inflow_volumes) == 28
    assert set(inflow_volumes.values()) == {500, 900}
    assert len(turn_ratio_templates) == 28
    assert turn_ratio_templates[(3, 1)] == 3


@pytest.mark.parametrize('kind, inflow, turn_ratio', [
    (INFLOWS, 'balanced_999', 'per_intersection_1-7'),
    (TURN_RATIOS, 'balanced_800', 'all_9'),
    (TURN_RATIOS, 'balanced_800', None),
])
def test_resolve_demand_lists_available_patterns(kind, inflow, turn_ratio):
    layout_dir_path = findLayoutDirPath(ROOT_DIR_PATH / 'layout', '7-4-1')

    with pytest.raises(DemandPatternError, match='balanced_800' if kind == INFLOWS else 'per_intersection_1-7'):
        resolveDemand(layout_dir_path, ROOT_DIR_PATH, inflow, turn_ratio)
