"""SUMO の位置 -> Vissim の位置の変換のテスト（SUMO なし）。"""
import pytest

from objects.simulator.backends.sumo.positions import LanePositionMap
from tests.unit.backends.test_sumo_conversion import load


@pytest.fixture(scope='module')
def positions():
    _, _, mapping = load('1-4-1')
    return LanePositionMap(mapping), mapping


def test_downstream_end_of_split_link_is_link_end(positions):
    position_map, mapping = positions
    lane_length = mapping['lane_lengths']['1[1]_0']
    link_length = mapping['links'][1]['length']

    assert position_map.toVissim('1[1]_0', lane_length) == (1, 1, pytest.approx(link_length))


def test_upstream_part_is_continuous_through_joint(positions):
    position_map, mapping = positions
    lengths = mapping['lane_lengths']
    end_of_first = position_map.toVissim('1[0]_0', lengths['1[0]_0'])[2]
    start_of_joint = position_map.toVissim(':0_1_0', 0.0)[2]
    end_of_joint = position_map.toVissim(':0_1_0', lengths[':0_1_0'])[2]
    start_of_second = position_map.toVissim('1[1]_0', 0.0)[2]

    assert end_of_first == pytest.approx(start_of_joint)
    assert end_of_joint == pytest.approx(start_of_second)


def test_position_is_clamped_to_link(positions):
    position_map, _ = positions

    assert position_map.toVissim('1[0]_0', 0.0)[2] >= 0.0


def test_connector_is_scaled_to_vissim_length(positions):
    position_map, mapping = positions
    via = mapping['connectors'][10005]['lanes'][0]['via']
    total = sum(mapping['lane_lengths'][lane_id] for lane_id in via)

    assert position_map.toVissim(via[0], 0.0) == (10005, 1, 0.0)
    link_no, lane, position = position_map.toVissim(via[-1], mapping['lane_lengths'][via[-1]])
    assert (link_no, lane) == (10005, 1)
    assert position == pytest.approx(mapping['connectors'][10005]['length'])
    assert total > 0


def test_unknown_lane(positions):
    position_map, _ = positions

    assert position_map.toVissim('nowhere_0', 1.0) is None
