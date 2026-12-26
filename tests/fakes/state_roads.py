"""状態量の計算（`LocalAgent._getVehiclesDf` / `_getState`，`objects/controllers/drl/road_observations.py`）が読む属性を持つ流入道路。

`tests/fakes/intersection.py` の `make_road` に，車両データと道路の計測値を足したもの。
下流の道路の観測のテスト用に，出口の道路と短い流出道路も作る。
"""
from tests.fakes.intersection import (
    LEFT,
    OUT_LINK_ID,
    RIGHT,
    STRAIGHT,
    make_container,
    make_link,
    make_road,
    make_vehicles_df,
)
from tests.fakes.stubs import StubObject

RED, GREEN = 1, 3


def road_vehicles(road_id):
    """道路 road_id の車両。リンク ID は tests/fakes/intersection.py の決まり（main: +1, connector: +2, right: +3）。"""
    base_id = 100 * road_id
    main, connector, right = base_id + 1, base_id + 2, base_id + 3
    rows = [
        # 本線の分岐の手前にいて，右折車線へ入る車
        {'position': 100.0, 'speed': 8.0, 'link_id': main, 'next_link_id': connector, 'route_id': RIGHT},
        # 本線を直進する車（停止線の近く）
        {'position': 190.0, 'speed': 0.0, 'link_id': main, 'next_link_id': OUT_LINK_ID, 'route_id': STRAIGHT},
        # 本線を左折する車（停止線から遠い）
        {'position': 20.0, 'speed': 14.0, 'link_id': main, 'next_link_id': OUT_LINK_ID, 'route_id': LEFT,
         'length': 10.0},
        # connector 上の右折車
        {'position': 2.0, 'speed': 5.0, 'link_id': connector, 'next_link_id': right, 'route_id': RIGHT},
        # 右折車線の車（2 台）
        {'position': 40.0, 'speed': 0.0, 'link_id': right, 'next_link_id': OUT_LINK_ID, 'route_id': RIGHT},
        {'position': 30.0, 'speed': 0.0, 'link_id': right, 'next_link_id': OUT_LINK_ID, 'route_id': RIGHT},
        # 進路の決まっていない車（除かれる）
        {'position': 5.0, 'speed': 12.0, 'link_id': main, 'next_link_id': OUT_LINK_ID, 'route_id': 0},
        # 本線の直進車（車線あたりの車両数の上限を超える分）
        {'position': 170.0, 'speed': 1.0, 'link_id': main, 'next_link_id': OUT_LINK_ID, 'route_id': STRAIGHT},
        {'position': 150.0, 'speed': 2.0, 'link_id': main, 'next_link_id': OUT_LINK_ID, 'route_id': STRAIGHT},
    ]
    return make_vehicles_df([{**row, 'road_id': road_id} for row in rows])


def make_state_road(road_id, branch=True, vehicles_df=None, **attributes):
    road = make_road(road_id, branch=branch, **attributes)
    vehicles_df = vehicles_df if vehicles_df is not None else road_vehicles(road_id)
    road.set('vehicles_df', vehicles_df)

    # Lane.num_vehicles は，そのリンクのその車線にいる車両の数（進路の決まっていない車も含む。objects/links.py）
    for link in road.links.getAll():
        for lane in link.lanes.getAll():
            on_lane = (vehicles_df['link_id'] == link.get('id')) & (vehicles_df['lane_id'] == lane.get('id'))
            lane.set('num_vehicles', int(on_lane.sum()))

    road.set('close_threshold', 60.0)
    road.set('route_signal_color_map', {LEFT: RED, STRAIGHT: GREEN, RIGHT: RED})
    road.set('max_queue_length', 12.5 * road_id)
    road.set('average_delay', 7.0 * road_id)
    road.set('inflow_rate', 0.1 * road_id)
    road.set('turn_ratios', {LEFT: 1, STRAIGHT: 3, RIGHT: 1})
    return road


def make_exit_road(road_id, length=300.0, max_speed=50, flow_rate=0.25, vehicles=(), with_collection_point=True):
    """網の外へ出る流出道路（分岐なし・1 車線）。車両は進路が決まっていない（route_id 0, next_link_id は nan）。

    vehicles: (position, speed) のリスト
    """
    main = make_link(100 * road_id + 1, 'main', length, 1)
    vehicles_df = make_vehicles_df([
        {'position': position, 'speed': speed, 'link_id': main.get('id'), 'next_link_id': float('nan'),
         'route_id': 0, 'road_id': road_id}
        for position, speed in vehicles
    ])
    main.lanes[1].set('num_vehicles', len(vehicles))

    points = []
    if with_collection_point:
        points.append(StubObject(id=1, type='output', flow_rate=flow_rate))

    return StubObject(
        id=road_id, type=1, length=length, max_speed=max_speed,
        main_link=main, links=make_container(main),
        vehicles_df=vehicles_df,
        average_delay=0,
        data_collection_points=make_container(*points),
        output_intersection=None, downstream_road=None,
    )


def make_output_road(road_id, downstream_road, num_roads=4):
    """次の交差点の流入道路 downstream_road につながる短い流出道路。"""
    downstream_road.set('output_intersection', StubObject(num_roads=num_roads))
    return StubObject(id=road_id, downstream_road=downstream_road)
