"""流入道路 1 本分の観測（`objects/controllers/drl/road_observations.py`）のテスト。"""
import pytest
import torch

from objects.controllers.drl.road_observations import (
    MAX_DELAY,
    REFERENCE_INFLOW_RATE,
    DownstreamRoad,
    ExitRoadObserver,
    RoadObserver,
)
from tests.fakes.intersection import LEFT, RIGHT, STRAIGHT, make_vehicles_df
from tests.fakes.stubs import StubObject
from tests.fakes.state_roads import make_exit_road, make_output_road, make_state_road

NUM_ROADS = 4


def test_length_info_of_branching_road():
    observer = RoadObserver(make_state_road(1))

    assert observer.length_info_map == {
        101: {'length': 200.0, 'start_pos': 0, 'signal_pos': 200.0},
        102: {'length': 5.0, 'start_pos': 150.0, 'signal_pos': 200.0},
        103: {'length': 45.0, 'start_pos': 155.0, 'signal_pos': 200.0},
    }
    assert observer.branch_pos == 150.0


def test_road_without_branch_has_no_branch_pos():
    observer = RoadObserver(make_state_road(4, branch=False))

    assert observer.length_info_map == {401: {'length': 200.0, 'start_pos': 0, 'signal_pos': 200.0}}
    assert observer.branch_pos is None


def test_lanes_are_ordered_right_main_left():
    observer = RoadObserver(make_state_road(1))

    assert [(lane.link.get('type'), lane.get('id')) for lane in observer.lanes_map.values()] == [('right', 1), ('main', 1)]
    assert list(observer.lanes_map.keys()) == [1, 2]


def test_vehicles_df_has_positions_and_waiting_lane():
    observer = RoadObserver(make_state_road(1))

    vehicles_df = observer.makeVehiclesDf()

    # 進路の決まっていない車は除き，入口からの位置の大きい順（停止線に近い順）に並ぶ
    assert vehicles_df['position_1'].tolist() == [195.0, 190.0, 185.0, 170.0, 152.0, 150.0, 100.0, 20.0]
    assert vehicles_df['position_2'].tolist() == [5.0, 10.0, 15.0, 30.0, 48.0, 50.0, 100.0, 180.0]
    # connector 上の車と，connector に入る手前の本線の車は右折車線（103）で待つ
    assert vehicles_df.loc[vehicles_df['position_1'] == 152.0, 'wait_link_id'].item() == 103
    assert vehicles_df.loc[vehicles_df['position_1'] == 100.0, 'wait_link_id'].item() == 103
    assert 'wait_flg' not in vehicles_df.columns


def test_vehicles_df_of_empty_road_has_columns():
    observer = RoadObserver(make_state_road(4, branch=False, vehicles_df=make_vehicles_df([])))

    vehicles_df = observer.makeVehiclesDf()

    assert vehicles_df.empty
    assert {'position_1', 'position_2', 'wait_link_id', 'wait_lane_id'} <= set(vehicles_df.columns)


def test_split_by_lane_puts_connector_vehicles_on_branch_lane():
    observer = RoadObserver(make_state_road(1))

    lane_vehicles_df_map = observer.splitByLane(observer.makeVehiclesDf())

    assert lane_vehicles_df_map[1]['position_2'].tolist() == [5.0, 15.0, 48.0]
    assert lane_vehicles_df_map[2]['position_2'].tolist() == [10.0, 30.0, 50.0, 100.0, 180.0]


def test_road_features():
    observer = RoadObserver(make_state_road(2))

    features = observer.makeRoadFeatures()

    assert features == pytest.approx([
        25.0 / 200.0,
        14.0 / MAX_DELAY,
        0.2 / (REFERENCE_INFLOW_RATE * 1),
        1 / 5, 3 / 5, 1 / 5,
    ])


def test_lane_features():
    observer = RoadObserver(make_state_road(1))
    right_lane = observer.lanes_map[1]

    features = observer.makeLaneFeatures(right_lane, spacing=5.0, max_length=250.0)

    # 右折車線（45 m）に 2 台
    assert features == pytest.approx([2 / (45.0 / 5.0), 45.0 / 250.0, 0, 0, 1])


def test_vehicle_features_are_truncated_and_padded():
    observer = RoadObserver(make_state_road(1))
    lane_vehicles_df_map = observer.splitByLane(observer.makeVehiclesDf())

    truncated = observer.makeVehicleFeatures(lane_vehicles_df_map[2], num_roads=NUM_ROADS, num_vehicles=2)
    padded = observer.makeVehicleFeatures(lane_vehicles_df_map[1], num_roads=NUM_ROADS, num_vehicles=4)

    assert len(truncated) == 2
    assert truncated[0] == pytest.approx([0, 0, 1, 0, 10.0 / 200.0, 0.0 / 50, 1])
    assert truncated[1] == pytest.approx([0, 0, 1, 0, 30.0 / 200.0, 1.0 / 50, 1])
    assert padded[3] == [0] * (NUM_ROADS + 3)
    assert padded[0] == pytest.approx([0, 0, 0, 1, 5.0 / 200.0, 0.0, 1])


def test_road_state_has_same_shape_as_local_agent_state():
    observer = RoadObserver(make_state_road(1))
    lane_vehicles_df_map = observer.splitByLane(observer.makeVehiclesDf())

    road_state = observer.makeRoadState(
        lane_vehicles_df_map, num_roads=NUM_ROADS, num_vehicles=3, spacing=6.0, max_length=200.0,
    )

    assert set(road_state) == {'road', 'lanes'}
    assert road_state['road'].shape == (6,)
    assert set(road_state['lanes']) == {'lane_1', 'lane_2'}
    assert road_state['lanes']['lane_1']['lane'].dtype == torch.float32
    assert road_state['lanes']['lane_1']['vehicles'].shape == (3, NUM_ROADS + 3)


# --- 出口の道路 ---

def test_exit_road_vehicles_keep_unrouted_and_measure_to_road_end():
    observer = ExitRoadObserver(make_exit_road(9, vehicles=[(50.0, 10.0), (280.0, 15.0)]), num_roads=NUM_ROADS)

    vehicles_df = observer.makeVehiclesDf()

    # 進路の決まっていない車も除かず，道路の終わりに近い順に並ぶ
    assert vehicles_df['position_1'].tolist() == [280.0, 50.0]
    assert vehicles_df['position_2'].tolist() == [20.0, 250.0]
    assert vehicles_df['wait_link_id'].tolist() == [901, 901]


def test_exit_road_features():
    observer = ExitRoadObserver(make_exit_road(9, flow_rate=0.25), num_roads=NUM_ROADS)

    # [列長 0，遅れ（計測がないので 0），流入率（入口のデータ収集点），右左折率 0]
    assert observer.makeRoadFeatures() == pytest.approx([0.0, 0.0, 0.25 / REFERENCE_INFLOW_RATE, 0, 0, 0])


def test_exit_road_without_collection_point_has_zero_inflow():
    observer = ExitRoadObserver(make_exit_road(9, with_collection_point=False), num_roads=NUM_ROADS)

    assert observer.makeRoadFeatures()[2] == 0.0


def test_exit_road_vehicle_features_have_no_route():
    observer = ExitRoadObserver(make_exit_road(9, length=300.0, vehicles=[(270.0, 25.0)]), num_roads=NUM_ROADS)
    lane_vehicles_df_map = observer.splitByLane(observer.makeVehiclesDf())

    features = observer.makeVehicleFeatures(lane_vehicles_df_map[1], num_roads=NUM_ROADS, num_vehicles=2)

    assert features[0] == pytest.approx([0, 0, 0, 0, 30.0 / 300.0, 25.0 / 50, 1])
    assert features[1] == [0] * (NUM_ROADS + 3)


# --- 下流の道路 ---

def make_downstream_state(downstream_road, num_vehicles=2):
    return downstream_road.makeState(num_roads=NUM_ROADS, num_vehicles=num_vehicles, spacing=6.0, max_length=200.0)


def test_inner_downstream_is_next_input_road_with_exit_flag_zero():
    next_road = make_state_road(5)
    reference = RoadObserver(make_state_road(1))
    downstream_road = DownstreamRoad(make_output_road(20, next_road), reference, num_roads=NUM_ROADS)

    state = make_downstream_state(downstream_road)

    next_observer = RoadObserver(next_road)
    expected = next_observer.makeRoadState(
        next_observer.splitByLane(next_observer.makeVehiclesDf()),
        num_roads=NUM_ROADS, num_vehicles=2, spacing=6.0, max_length=200.0,
    )
    assert downstream_road.exit_flg == 0
    assert state['road'].tolist() == pytest.approx(expected['road'].tolist() + [0])
    for lane_name in ['lane_1', 'lane_2']:
        assert torch.equal(state['lanes'][lane_name]['lane'], expected['lanes'][lane_name]['lane'])
        assert torch.equal(state['lanes'][lane_name]['vehicles'], expected['lanes'][lane_name]['vehicles'])


def test_single_road_to_next_intersection_is_observed_as_input_road():
    # 交差点の間の道路が 1 本の形では，流出道路そのものが次の交差点の流入道路
    split = DownstreamRoad(make_output_road(20, make_state_road(5)), RoadObserver(make_state_road(1)), num_roads=NUM_ROADS)
    road = make_state_road(5, downstream_road=None, output_intersection=StubObject(num_roads=NUM_ROADS))
    single = DownstreamRoad(road, RoadObserver(make_state_road(1)), num_roads=NUM_ROADS)

    state, expected = make_downstream_state(single), make_downstream_state(split)

    assert single.exit_flg == 0
    assert torch.equal(state['road'], expected['road'])
    for lane_name in ['lane_1', 'lane_2']:
        assert torch.equal(state['lanes'][lane_name]['lane'], expected['lanes'][lane_name]['lane'])
        assert torch.equal(state['lanes'][lane_name]['vehicles'], expected['lanes'][lane_name]['vehicles'])


def test_exit_downstream_puts_main_lane_at_reference_main_position_and_pads_branch():
    reference = RoadObserver(make_state_road(1))  # 車線 1: 右折，車線 2: 本線
    exit_road = make_exit_road(9, vehicles=[(270.0, 25.0)])
    downstream_road = DownstreamRoad(exit_road, reference, num_roads=NUM_ROADS)

    state = make_downstream_state(downstream_road)

    assert downstream_road.exit_flg == 1
    assert state['road'][-1].item() == 1
    assert torch.count_nonzero(state['lanes']['lane_1']['lane']) == 0
    assert torch.count_nonzero(state['lanes']['lane_1']['vehicles']) == 0
    assert state['lanes']['lane_1']['vehicles'].shape == (2, NUM_ROADS + 3)
    # 本線の位置に出口の車線が入る
    assert state['lanes']['lane_2']['lane'].tolist() == pytest.approx([1 / (300.0 / 6.0), 300.0 / 200.0, 0, 1, 0])
    assert state['lanes']['lane_2']['vehicles'][0].tolist() == pytest.approx([0, 0, 0, 0, 30.0 / 300.0, 25.0 / 50, 1])


def test_inner_downstream_with_different_lane_count_raises():
    reference = RoadObserver(make_state_road(1))  # 2 車線
    next_road = make_state_road(5, branch=False)  # 1 車線

    with pytest.raises(NotImplementedError):
        DownstreamRoad(make_output_road(20, next_road), reference, num_roads=NUM_ROADS)


def test_inner_downstream_with_different_number_of_roads_raises():
    reference = RoadObserver(make_state_road(1))

    with pytest.raises(NotImplementedError):
        DownstreamRoad(make_output_road(20, make_state_road(5), num_roads=3), reference, num_roads=NUM_ROADS)


def test_exit_downstream_with_more_main_lanes_than_reference_raises():
    reference = RoadObserver(make_state_road(4, branch=False))  # 本線 1 車線
    exit_road = make_exit_road(9)
    exit_road.main_link.lanes.add(exit_road.main_link.lanes[1].__class__(id=2, link=exit_road.main_link, length=300.0, num_vehicles=0))

    with pytest.raises(NotImplementedError):
        DownstreamRoad(exit_road, reference, num_roads=NUM_ROADS)
