"""SUMO への変換の対応表と検査のテスト（SUMO なし）。

tests/fixtures/sumo/<レイアウト>.net.xml は，SUMO 1.25.0 で
`python -m objects.simulator.backends.sumo.conversion 1-4-1 7-4-3` が作った network.net.xml をコピーしたもの。
"""
from pathlib import Path

import pandas as pd
import pytest

from libs.layout import findLayoutDirPath, getVissimFilePathMap
from objects.simulator.backends.sumo.conversion import (
    ConversionError, buildMapping, buildSignalMapping, edgeLink, findPhaseConflicts, findSignalJunctions,
    parseSumoNet, phaseGroups,
)
from objects.simulator.backends.sumo.inpx_topology import readInpx

ROOT_DIR_PATH = Path(__file__).resolve().parents[3]
SUMO_FIXTURE_DIR_PATH = ROOT_DIR_PATH / 'tests' / 'fixtures' / 'sumo'
PHASES_4 = phaseGroups(pd.read_csv(ROOT_DIR_PATH / 'config' / 'meta' / 'phases' / 'phases_4.csv', index_col=False))


def load(layout_name):
    inpx = readInpx(getVissimFilePathMap(findLayoutDirPath(ROOT_DIR_PATH / 'layout', layout_name))['inpx'])
    sumo_net = parseSumoNet(SUMO_FIXTURE_DIR_PATH / f'{layout_name}.net.xml')
    mapping = buildMapping(inpx, sumo_net)
    mapping['signals'] = buildSignalMapping(inpx, mapping, findSignalJunctions(inpx, sumo_net), sumo_net)
    return inpx, sumo_net, mapping


def test_edge_link():
    assert edgeLink('1[1]') == (1, 1)
    assert edgeLink('12') == (12, 0)
    assert edgeLink(':1_0') == (None, None)


def test_split_link_keeps_order_and_joint():
    _, _, mapping = load('1-4-1')

    assert mapping['links'][1]['edges'] == ['1[0]', '1[1]']
    assert mapping['links'][1]['joints'] == [{0: [':0_1_0']}]
    assert mapping['links'][9]['edges'] == ['9']


def test_connectors_map_to_connections():
    _, _, mapping = load('1-4-1')

    branch = mapping['connectors'][10000]
    assert (branch['from_link'], branch['to_link']) == (1, 9)
    assert branch['lanes'][0]['from_edge'] == '1[0]'
    assert branch['lanes'][0]['tl'] is None

    signalized = mapping['connectors'][10005]
    assert signalized['lanes'][0]['tl'] == '1'
    assert signalized['lanes'][0]['link_index'] == 10


def test_signal_groups_of_single_intersection():
    # 調査（docs/todo/open-source-traffic-simulators.md 付録）で手で確かめた linkIndex -> グループの並び
    _, _, mapping = load('1-4-1')
    expected = [5, 4, 9, 8, 7, 12, 11, 10, 3, 2, 1, 6]

    signal = mapping['signals'][1]
    assert signal['tl'] == '1'
    assert signal['num_links'] == 12
    assert signal['unsignalled'] == []
    assert {index: group for group, indices in signal['groups'].items() for index in indices} == dict(enumerate(expected))


def test_no_phase_conflicts_on_single_intersection():
    _, sumo_net, mapping = load('1-4-1')

    assert findPhaseConflicts(mapping['signals'], mapping, sumo_net, PHASES_4) == []


def test_no_branch_layout_has_conflicts():
    # 7-4-3 は右側通行のまま変換すると，現示 3・4 以外の 15 現示で競合する（調査 2 章）
    _, sumo_net, mapping = load('7-4-3')

    conflicts = findPhaseConflicts(mapping['signals'], mapping, sumo_net, PHASES_4)
    conflict_phases = {(conflict['controller'], conflict['phase']) for conflict in conflicts}
    assert len(conflict_phases) == 7 * 15
    assert {phase for _, phase in conflict_phases} == set(PHASES_4) - {3, 4}


def test_missing_connection_stops_conversion():
    inpx, sumo_net, _ = load('1-4-1')
    sumo_net['connections'] = [c for c in sumo_net['connections'] if not (c['from'] == '5[1]' and c['to'] == '2')]

    with pytest.raises(ConversionError, match='コネクタ 10005'):
        buildMapping(inpx, sumo_net)


def test_lane_count_mismatch_stops_conversion():
    inpx, sumo_net, _ = load('1-4-1')
    sumo_net['edges']['2']['lanes'].append('2_1')

    with pytest.raises(ConversionError, match='リンク 2 の車線数'):
        buildMapping(inpx, sumo_net)
