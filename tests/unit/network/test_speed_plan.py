"""希望速度・右左折の速度・車種の割合を決める関数のテスト（docs/design/unify-speed-settings.md 方針 1）。"""
import math
from pathlib import Path

import pandas as pd
import pytest

from libs.layout import findLayoutDirPath, getVissimFilePathMap
from objects.network.speed_plan import (
    buildSpeedPlan,
    desiredSpeedRange,
    readVehicleMix,
    turnRadius,
    turnSpeedRange,
)
from objects.simulator.backends.sumo.inpx_topology import readInpx

ROOT_DIR_PATH = Path(__file__).resolve().parents[3]


def arc(radius, start_deg, end_deg, num_points=11, center=(0.0, 0.0)):
    angles = [math.radians(start_deg + (end_deg - start_deg) * i / (num_points - 1)) for i in range(num_points)]
    return [(center[0] + radius * math.cos(a), center[1] + radius * math.sin(a)) for a in angles]


# ---------------------------------------------------------------------------
# desiredSpeedRange
# ---------------------------------------------------------------------------
def test_desired_speed_range_adds_offset_to_max_speed():
    assert desiredSpeedRange(60, (-2, 8)) == (58.0, 68.0)


def test_desired_speed_range_rejects_reversed_offset():
    with pytest.raises(ValueError):
        desiredSpeedRange(60, (8, -2))


# ---------------------------------------------------------------------------
# turnRadius
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('radius', [8.0, 12.5, 30.0])
def test_turn_radius_of_quarter_circle(radius):
    assert turnRadius(arc(radius, 180, 270)) == pytest.approx(radius, rel=1e-6)


def test_turn_radius_does_not_depend_on_point_spacing():
    uneven = arc(15.0, 0, 10, num_points=5) + arc(15.0, 15, 90, num_points=3)
    assert turnRadius(uneven) == pytest.approx(15.0, rel=1e-6)


def test_turn_radius_of_straight_line_is_infinite():
    assert turnRadius([(0, 0), (5, 0), (10, 0)]) == math.inf


def test_turn_radius_of_too_few_points_is_infinite():
    assert turnRadius([(0, 0), (5, 5)]) == math.inf


# ---------------------------------------------------------------------------
# turnSpeedRange
# ---------------------------------------------------------------------------
def test_turn_speed_follows_lateral_acceleration():
    # v = sqrt(3.0 * 12) = 6 m/s = 21.6 km/h。幅は希望速度と同じ比率（58/60〜68/60）
    low, high = turnSpeedRange(12.0, 3.0, 60, (-2, 8))
    assert low == pytest.approx(21.6 * 58 / 60)
    assert high == pytest.approx(21.6 * 68 / 60)


def test_turn_speed_is_capped_by_max_speed():
    assert turnSpeedRange(1000.0, 3.0, 60, (-2, 8)) == desiredSpeedRange(60, (-2, 8))
    assert turnSpeedRange(math.inf, 3.0, 60, (-2, 8)) == desiredSpeedRange(60, (-2, 8))


def test_turn_speed_rejects_non_positive_acceleration():
    with pytest.raises(ValueError):
        turnSpeedRange(12.0, 0.0, 60, (-2, 8))


# ---------------------------------------------------------------------------
# readVehicleMix
# ---------------------------------------------------------------------------
def test_read_vehicle_mix(tmp_path):
    path = tmp_path / 'vehicles.csv'
    path.write_text('category,vissim_vehicle_type,share\nCAR,100,0.98\nHGV,200,0.02\n', encoding='utf-8')
    assert readVehicleMix(path) == [
        {'category': 'CAR', 'vissim_vehicle_type': 100, 'share': 0.98},
        {'category': 'HGV', 'vissim_vehicle_type': 200, 'share': 0.02},
    ]


def test_read_vehicle_mix_rejects_shares_not_summing_to_one(tmp_path):
    path = tmp_path / 'vehicles.csv'
    path.write_text('category,vissim_vehicle_type,share\nCAR,100,0.9\nHGV,200,0.02\n', encoding='utf-8')
    with pytest.raises(ValueError):
        readVehicleMix(path)


def test_project_vehicle_mix_matches_current_inpx():
    mix = readVehicleMix(ROOT_DIR_PATH / 'config' / 'meta' / 'vehicles.csv')
    assert {(row['category'], row['vissim_vehicle_type'], row['share']) for row in mix} == {
        ('CAR', 100, 0.98), ('HGV', 200, 0.02),
    }


# ---------------------------------------------------------------------------
# buildSpeedPlan（1-4-1）
# ---------------------------------------------------------------------------
TRAFFIC = {'desired_speed_offset_kmh': (-2, 8), 'turn_lateral_acceleration': 3.0}
MIX = [
    {'category': 'CAR', 'vissim_vehicle_type': 100, 'share': 0.98},
    {'category': 'HGV', 'vissim_vehicle_type': 200, 'share': 0.02},
]


def layout_inputs(layout_name):
    """layout_name: レイアウトの名前，または layout/ からの相対パス（legacy/ の下も指せる）。"""
    if '/' in layout_name:
        layout_dir_path = ROOT_DIR_PATH / 'layout' / layout_name
    else:
        layout_dir_path = findLayoutDirPath(ROOT_DIR_PATH / 'layout', layout_name)
    inpx = readInpx(getVissimFilePathMap(layout_dir_path)['inpx'])
    roads_df = pd.read_csv(layout_dir_path / 'roads.csv', index_col=False)
    road_link_tags_df = pd.read_csv(layout_dir_path / 'road_link_tags.csv', index_col=False)
    return inpx, roads_df, road_link_tags_df


@pytest.fixture(scope='module')
def plan_1_4_1():
    inpx, roads_df, road_link_tags_df = layout_inputs('1-4-1')
    return inpx, buildSpeedPlan(inpx, roads_df, road_link_tags_df, TRAFFIC, MIX)


def test_inpx_reads_speed_elements():
    inpx, _, _ = layout_inputs('1-4-1')
    assert len(inpx['desired_speed_decisions']) == 12
    assert len(inpx['reduced_speed_areas']) == 8
    area = inpx['reduced_speed_areas'][0]
    assert area['link'] == 10005 and area['vehicle_classes'] == [10, 20, 30]


def test_plan_entry_speed_is_desired_speed_of_input_roads(plan_1_4_1):
    _, plan = plan_1_4_1
    assert plan['entry_speed'] == (58.0, 68.0)
    assert plan['vehicle_mix'] == MIX


def test_plan_gives_every_road_its_desired_speed(plan_1_4_1):
    _, plan = plan_1_4_1
    assert plan['road_speeds'] == {road_id: (58.0, 68.0) for road_id in range(1, 9)}


def test_plan_gives_every_desired_speed_decision_a_range(plan_1_4_1):
    inpx, plan = plan_1_4_1
    assert set(plan['desired_speed_decisions']) == {d['no'] for d in inpx['desired_speed_decisions']}
    assert {item['speed'] for item in plan['desired_speed_decisions'].values()} == {(58.0, 68.0)}
    assert all(item['vehicle_classes'] == [10, 20, 30] for item in plan['desired_speed_decisions'].values())


def test_plan_turn_speeds_come_from_connector_radius(plan_1_4_1):
    inpx, plan = plan_1_4_1
    assert set(plan['reduced_speed_areas']) == {area['no'] for area in inpx['reduced_speed_areas']}
    links = {link['no']: link for link in inpx['links']}
    for area in inpx['reduced_speed_areas']:
        expected = turnSpeedRange(turnRadius(links[area['link']]['points']), 3.0, 60, (-2, 8))
        assert plan['reduced_speed_areas'][area['no']]['speed'] == pytest.approx(expected)
        assert plan['reduced_speed_areas'][area['no']]['vehicle_classes'] == [10, 20, 30]
        assert plan['connector_speeds'][area['link']] == pytest.approx(expected)
    # 曲がる半径の小さい進路（約 11〜13 m）が 4 本，大きい進路（約 17〜19 m）が 4 本あり，どちらも直進より遅い
    lows = sorted(item['speed'][0] for item in plan['reduced_speed_areas'].values())
    assert max(lows[:4]) < min(lows[4:]) and max(lows) < 58


def test_plan_rejects_input_roads_with_different_max_speed():
    inpx, roads_df, road_link_tags_df = layout_inputs('1-4-1')
    roads_df = roads_df.copy()
    roads_df.loc[roads_df['id'] == 1, 'max_speed'] = 50
    with pytest.raises(ValueError):
        buildSpeedPlan(inpx, roads_df, road_link_tags_df, TRAFFIC, MIX)


def test_plan_speed_factor_is_desired_speed_over_max_speed(plan_1_4_1):
    _, plan = plan_1_4_1
    assert plan['speed_factor'] == pytest.approx((58 / 60, 68 / 60))


def test_plan_link_levels_cover_every_link(plan_1_4_1):
    inpx, plan = plan_1_4_1
    assert set(plan['link_levels']) == {link['no'] for link in inpx['links']}
    turning = {area['link'] for area in inpx['reduced_speed_areas']}
    for link in inpx['links']:
        level = plan['link_levels'][link['no']]
        if link['no'] in turning:
            # 右左折の速度の区間 = 水準 × speed_factor
            low, high = plan['connector_speeds'][link['no']]
            assert (low, high) == pytest.approx((level * 58 / 60, level * 68 / 60))
            assert level < 60
        else:
            assert level == 60.0  # 道路のリンクと，減速区間のないコネクタ（直進など）


@pytest.mark.parametrize('layout_name', sorted(
    path.parent.relative_to(ROOT_DIR_PATH / 'layout').as_posix()
    for path in (ROOT_DIR_PATH / 'layout').glob('*/*/roads.csv')
))
def test_plan_can_be_built_for_every_layout(layout_name):
    inpx, roads_df, road_link_tags_df = layout_inputs(layout_name)
    plan = buildSpeedPlan(inpx, roads_df, road_link_tags_df, TRAFFIC, MIX)
    assert len(plan['reduced_speed_areas']) == len(inpx['reduced_speed_areas'])
    assert all(0 < level <= 60 for level in plan['link_levels'].values())
