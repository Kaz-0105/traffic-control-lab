"""MaxPressureController の pressure_type: movable の仕様テスト（docs/design/max-pressure-movable-vehicles.md）。

SUMO の 9-4-1・all_6・balanced_800 で実際に固まった交差点 1 の車の並び（491 秒。
docs/investigations/max-pressure-gridlock.md）を再現し，standard と movable が選ぶフェーズを確かめる。
"""
import pytest

from libs.container import Container
from objects.controllers.max_pressure.max_pressure_controllers import MaxPressureController
from tests.fakes.intersection import load_phase_map, make_road, make_vehicles_df
from tests.fakes.stubs import StubConfig, StubObject

NUM_ROADS = 4
ROUTE_IDS = {'L': 1, 'S': 2, 'R': 3}

# 流入道路の order: (本線の長さ, 本線の並び（先頭から）, 右折車線の台数)
GRIDLOCK = {
    1: (300, 'SLLLLLLSLRRLLRRLRRRLLRRRLSLLLRLRRRSLLLLSRR', 0),
    2: (160, 'SLLSLLLSSRRRRRRL', 3),
    3: (160, 'SLLLSSSLRRSLLRRRRRLRLRR', 0),
    4: (300, 'SLSLLLLLLRSSLLLLRRLLLRLRRLRRLRRRRLLSRLLRL', 0),
}


def make_input_road(road_id, main_length, routes, num_right):
    road = make_road(road_id, main_length=main_length, branch_from_pos=main_length - 50.0,
                     turn_ratios={1: 3, 2: 1, 3: 3})
    rows = [
        {'position': main_length - 7.0 * index, 'link_id': road.main_link.id, 'route_id': ROUTE_IDS[route], 'in_queue': 1}
        for index, route in enumerate(routes)
    ] + [
        {'position': 45.0 - 7.0 * index, 'link_id': road.right_link.id, 'route_id': 3, 'in_queue': 1}
        for index in range(num_right)
    ]
    road.vehicles_df = make_vehicles_df(rows)
    return road


def make_controller(state, pressure_type=None, blocked_output=None, count_type='all'):
    """blocked_output: 行き先が入口まで詰まっている流出道路の order。つながった道路網と同じく流出道路は 1 m で，
    車は先の流入道路にたまる。下流の台数の影響と分けるため，先の道路にいるのは入口の 1 台だけにする。"""
    input_roads, output_roads = Container(), Container()
    for order_id in range(1, NUM_ROADS + 1):
        input_roads.add(make_input_road(order_id, *state.get(order_id, (160, '', 0))), order_id)

        output_road = make_road(10 + order_id, branch=False, main_length=1.0)
        output_road.vehicles_df = make_vehicles_df([])
        output_road.downstream_road = output_road.output_intersection = None
        if order_id == blocked_output:
            downstream_road = make_input_road(100 + order_id, 160, '', 0)
            downstream_road.vehicles_df = make_vehicles_df(
                [{'position': 5.0, 'link_id': downstream_road.main_link.id, 'route_id': 2, 'in_queue': 1}])
            output_road.downstream_road = downstream_road
        output_roads.add(output_road, order_id)

    calls = []
    signal_controller = StubObject(
        phase_map=load_phase_map(NUM_ROADS), remaining_steps=0, current_phase_id=3, setPhases=calls.append)
    intersection = StubObject(id=1, num_roads=NUM_ROADS, input_roads=input_roads, output_roads=output_roads,
                              signal_controller=signal_controller)
    info = {'decision_steps': 5, 'count_type': count_type, 'phases': {'4-road': 4}}
    if pressure_type is not None:
        info.update(pressure_type=pressure_type, vehicle_gap=2.5)
    controllers = StubObject(config=StubConfig(max_pressure_info=info), executor=None, network=StubObject())
    return MaxPressureController(controllers, intersection, id=1), calls


@pytest.mark.parametrize('pressure_type', [None, 'standard'])
def test_standard_keeps_the_phase_that_moves_nobody(pressure_type):
    controller, calls = make_controller(GRIDLOCK, pressure_type)
    controller.update()
    assert calls == [[3] * 5]


def test_movable_leaves_the_gridlocked_phase():
    controller, calls = make_controller(GRIDLOCK, 'movable')
    controller.update()

    pressures = controller.get('phase_pressure_map')
    assert pressures[3] == 0            # 4 本とも先頭の直進車が塞いでいて 1 台も動けない
    assert pressures[4] == 3            # 道路 2 の右折車線の 3 台だけが動ける
    assert calls[0][0] in (1, 2)


def test_blocked_output_road_makes_movement_unmovable():
    # 道路 1 の直進 5 台は流出道路 order 3 へ行く。その入口が詰まっていれば，道路 2 の直進 2 台（order 4 へ）を選ぶ
    state = {1: (160, 'SSSSS', 0), 2: (160, 'SS', 0)}
    controller, calls = make_controller(state, 'movable')
    controller.update()
    assert calls == [[1] * 5]

    controller, calls = make_controller(state, 'movable', blocked_output=3)
    controller.update()
    assert calls == [[2] * 5]


@pytest.mark.parametrize('position, expected', [(5.0, [[2] * 5]), (100.0, [[1] * 5])])
def test_single_road_is_blocked_at_its_entry(position, expected):
    # 交差点の間の道路が 1 本の形。入口まで詰まっていれば空きなし，奥に止まっているだけなら空きあり
    controller, calls = make_controller({1: (160, 'SSSSS', 0), 2: (160, 'SS', 0)}, 'movable')
    road = make_input_road(103, 160, '', 0)
    road.vehicles_df = make_vehicles_df(
        [{'position': position, 'link_id': road.main_link.id, 'route_id': 2, 'in_queue': 1}])
    road.downstream_road = None
    road.output_intersection = StubObject(id=2)
    controller.output_roads.elements[3] = road

    controller.update()

    assert calls == expected


def test_count_type_queue_counts_only_queued_but_all_vehicles_block():
    controller, _ = make_controller({1: (160, 'SLL', 0)}, 'movable', count_type='queue')
    vehicles_df = controller.input_roads[1].vehicles_df
    vehicles_df['in_queue'] = [0, 1, 1]

    controller.update()

    pressures = controller.get('phase_pressure_map')
    assert pressures[1] == 2            # 左折・直進とも青。待ち行列の左折 2 台
    assert pressures[4] == 0            # 左折だけ青。先頭の直進車は数えないが，塞ぐ


def test_unknown_pressure_type_is_error():
    with pytest.raises(NotImplementedError):
        make_controller({}, 'unknown')
