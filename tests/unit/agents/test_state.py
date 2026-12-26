"""LocalAgent の状態量の作成（`_connectObjects` の道路の情報 → `_getVehiclesDf` → `_updateSpacing` → `_getState`）の特性テスト。

今の計算結果をそのまま期待値にしている（正しいかどうかは問わない）。
状態量の作り方を直すときは，ここの期待値も一緒に書き換える。
"""
from collections import deque

import numpy as np
import pytest
import torch

from libs.container import Container
from tests.fakes.intersection import make_container, make_vehicles_df
from tests.fakes.local_agent import make_local_agent
from objects.controllers.drl.road_observations import DownstreamRoad, RoadObserver
from tests.fakes.state_roads import RED, make_exit_road, make_output_road, make_state_road
from tests.fakes.stubs import StubObject

NUM_ROADS = 4
NUM_MAX_PHASES = 17


def make_input_roads():
    """道路 1〜3 は右折分岐あり，道路 4 は分岐なしで車両もいない。"""
    roads = make_container(
        make_state_road(1),
        make_state_road(2, main_length=220.0, branch_from_pos=170.0),
        make_state_road(3),
        make_state_road(4, branch=False, vehicles_df=make_vehicles_df([])),
    )
    roads.set('max_length', max(road.get('length') for road in roads.getAll()))
    return roads


def make_output_roads():
    """流出道路（方向の順番で引ける。Intersection.output_roads と同じ）。方向 1・3 は次の交差点の流入道路につながり，方向 2・4 は網の外へ出る。"""
    output_roads = Container()
    for order, road in enumerate([
        make_output_road(21, make_state_road(11)),
        make_exit_road(22, vehicles=[(120.0, 12.0)]),
        make_output_road(23, make_state_road(13, main_length=180.0, branch_from_pos=130.0)),
        make_exit_road(24),
    ], start=1):
        output_roads.add(road, order)
    return output_roads


def make_connected_agent(current_phase_id=5, num_vehicles=3, downstream_flg=False):
    """`_connectObjects` を通して，道路の情報（length_info_map など）を作った LocalAgent。"""
    input_roads = make_input_roads()
    num_lanes_map = {road_id: (2 if road_id != 4 else 1) for road_id in range(1, NUM_ROADS + 1)}

    master_agent = StubObject(
        local_agents=Container(),
        num_roads=NUM_ROADS,
        num_max_phases=NUM_MAX_PHASES,
        num_lanes_map=num_lanes_map,
        symmetry_phase_map={},
        active_phase_list=list(range(1, NUM_MAX_PHASES + 1)),
    )
    intersection = StubObject(
        input_roads=input_roads,
        output_roads=make_output_roads(),
        signal_controller=StubObject(phase_map={}),
        master_agent=master_agent,
        current_phase_id=current_phase_id,
    )

    agent = make_local_agent(
        id=1,
        reward_type='waiting_vehicles',
        weight_flg=False,
        reward_scaling_flg=False,
        data_augmentation_flg=False,
        downstream_flg=downstream_flg,
        num_vehicles=num_vehicles,
        spacing=6,
        state_record=deque(maxlen=2),
        RED=RED,
    )
    agent._connectObjects(intersection)
    return agent


def flatten(state, prefix=''):
    """state の dict を {'roads/road_1/road': ndarray, ...} にする。"""
    arrays = {}
    for key, value in state.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            arrays.update(flatten(value, prefix=f"{path}/"))
        else:
            arrays[path] = value.numpy()
    return arrays


def vehicles_df_records(vehicles_df_map):
    records = {}
    for (road_id, lane_id), vehicles_df in sorted(vehicles_df_map.items()):
        columns = sorted(vehicles_df.columns)
        records[f"road_{road_id}/lane_{lane_id}"] = [
            {column: (row[column].item() if isinstance(row[column], np.generic) else row[column]) for column in columns}
            for _, row in vehicles_df.iterrows()
        ]
    return records


def test_road_information_from_connect_objects(snapshot):
    agent = make_connected_agent()

    snapshot.assert_match('length_info_map', {
        f"{road_id}-{link_id}": info for (road_id, link_id), info in sorted(agent.length_info_map.items())
    })
    snapshot.assert_match('branch_pos_map', {str(road_id): pos for road_id, pos in sorted(agent.branch_pos_map.items())})
    snapshot.assert_match('lanes_map', {
        str(road_id): {str(lane_id): [lane.link.get('id'), lane.get('id')] for lane_id, lane in lanes.items()}
        for road_id, lanes in agent.lanes_map.items()
    })


def test_vehicles_df_map(snapshot):
    agent = make_connected_agent()

    agent._getVehiclesDf()

    snapshot.assert_match('vehicles_df_map', vehicles_df_records(agent.vehicles_df_map))


def test_spacing_is_average_vehicle_length_plus_gap():
    agent = make_connected_agent()
    agent._getVehiclesDf()

    agent._updateSpacing()

    # 道路 1〜3 に 8 台ずつ（うち 1 台が 10 m，ほかは 4.5 m）
    assert agent.spacing == pytest.approx((4.5 * 7 + 10.0) / 8 + 1)


@pytest.mark.parametrize('current_phase_id', [0, 5])
def test_state(snapshot, current_phase_id):
    agent = make_connected_agent(current_phase_id=current_phase_id)
    agent._getVehiclesDf()
    agent._updateSpacing()

    agent._getState()

    state = agent.state_record[-1]
    snapshot.assert_match(f"state_phase_{current_phase_id}", flatten(state))


def make_state(downstream_flg):
    agent = make_connected_agent(downstream_flg=downstream_flg)
    agent._getVehiclesDf()
    agent._updateSpacing()
    agent._getState()
    return agent, agent.state_record[-1]


def test_state_has_no_downstream_roads_when_disabled():
    _, state = make_state(downstream_flg=False)

    assert set(state) == {'intersection', 'roads'}


def test_downstream_roads_follow_output_road_order():
    agent, state = make_state(downstream_flg=True)

    output_roads = agent.intersection.output_roads
    assert set(state['downstream_roads']) == {f"road_{order}" for order in range(1, NUM_ROADS + 1)}
    for order in range(1, NUM_ROADS + 1):
        expected = DownstreamRoad(output_roads[order], RoadObserver(agent.roads[order]), NUM_ROADS).makeState(
            num_roads=NUM_ROADS, num_vehicles=3, spacing=agent.spacing, max_length=agent.roads.get('max_length'),
        )
        actual = state['downstream_roads'][f"road_{order}"]
        assert torch.equal(actual['road'], expected['road'].unsqueeze(0))
        assert set(actual['lanes']) == set(expected['lanes'])
        for lane_name, lane_state in expected['lanes'].items():
            assert torch.equal(actual['lanes'][lane_name]['lane'], lane_state['lane'].unsqueeze(0))
            assert torch.equal(actual['lanes'][lane_name]['vehicles'], lane_state['vehicles'].unsqueeze(0))


def test_downstream_exit_flags():
    _, state = make_state(downstream_flg=True)

    exit_flags = [state['downstream_roads'][f"road_{order}"]['road'][0, -1].item() for order in range(1, NUM_ROADS + 1)]
    assert exit_flags == [0, 1, 0, 1]


def test_downstream_does_not_change_input_road_state():
    _, without = make_state(downstream_flg=False)
    _, with_downstream = make_state(downstream_flg=True)

    assert flatten({'intersection': with_downstream['intersection'], 'roads': with_downstream['roads']}).keys() == flatten(without).keys()
    for path, array in flatten(without).items():
        np.testing.assert_array_equal(flatten(with_downstream)[path], array)
