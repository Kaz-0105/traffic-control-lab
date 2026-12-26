"""`Link.update`（COM から車両データを取り，`vehicles_df` に整形する）の特性テスト。

車両データは `Links.fetchVehicleData` が `Net.Vehicles` から 1 回で取り，リンクごとに振り分ける。

`vehicles_df` は MPC / DRL が列・dtype・並び順まで前提にして読むので，今の出力をそのまま期待値にする。
"""
from libs.object import Object
from objects.network.links import Link, Links, groupVehicleRowsByLink
from tests.fakes.intersection import make_container
from tests.fakes.stubs import StubObject
from tests.fakes.vissim_com import FakeCom, FakeComCollection, InlineExecutor
from objects.simulator.simulator_port import FakeAdapter
from tests.helpers.frames import frame_to_snapshot

LINK_ID = 12


def vehicle(no, pos, lane, route=None, next_link=None, length=4.5, in_queue=False, speed=50.0, link_id=LINK_ID):
    return {
        'No': no, 'Pos': pos, 'Length': length, 'InQueue': in_queue, 'Speed': speed,
        'Lane': f"{link_id}-{lane}", 'VehRoutSta': route, 'NextLink': next_link,
    }


def make_routing_decisions():
    """経路決定 3（経路 1〜3）と 4（経路 1）。route_id は経路ごとに決めておく。"""
    return make_container(
        StubObject(id=3, vehicle_routes=make_container(
            StubObject(id=1, route_id=1), StubObject(id=2, route_id=2), StubObject(id=3, route_id=3),
        )),
        StubObject(id=4, vehicle_routes=make_container(StubObject(id=1, route_id=2))),
    )


def make_link(rows, road_id=5):
    """リンク 12 を持つ台帳を作り，rows を `Net.Vehicles` の行として渡す。"""
    network = StubObject(
        vehicle_routing_decisions=make_routing_decisions(),
        vissim=StubObject(simulator_port=FakeAdapter()),
        com=FakeCom(Vehicles=FakeComCollection(rows)),
    )
    ledger = Links(StubObject(config=None, executor=InlineExecutor()))
    ledger.network = network
    link = Link.__new__(Link)
    Object.__init__(link)
    link.id = LINK_ID
    link.executor = InlineExecutor()
    link.network = network
    link.links = ledger
    link.com = FakeCom()
    if road_id is not None:
        link.road = StubObject(id=road_id)
    ledger.add(link)
    return link


def update(link):
    """`Network.update` と同じく，一括取得してからリンクを更新する。"""
    link.links.fetchVehicleData()
    link.update()


ROWS = [
    vehicle(7, 120.5, lane=1, route='3-2', next_link=20.0, speed=0.0, in_queue=True),
    vehicle(3, 80.25, lane=2, route='4-1', next_link=None, length=10.0),
    vehicle(9, 150.0, lane=1, route=None, next_link=31),
    vehicle(11, 80.25, lane=1, route='3-3', next_link=20, speed=12.5),  # 位置が 3 番と同じ
    vehicle(15, 0.0, lane=2, route='3-1', next_link=None),
]


def test_vehicles_df(snapshot):
    link = make_link(ROWS)
    update(link)
    snapshot.assert_match('vehicles_df', frame_to_snapshot(link.vehicles_df))


def test_vehicles_df_without_road(snapshot):
    link = make_link(ROWS[:2], road_id=None)
    update(link)
    snapshot.assert_match('vehicles_df_without_road', frame_to_snapshot(link.vehicles_df))


def test_vehicles_df_when_all_next_links_are_none(snapshot):
    rows = [vehicle(1, 10.0, lane=1, route='3-1'), vehicle(2, 30.0, lane=1, route='3-2')]
    link = make_link(rows)
    update(link)
    snapshot.assert_match('vehicles_df_next_link_none', frame_to_snapshot(link.vehicles_df))


def test_vehicle_data_is_fetched_in_one_com_call():
    link = make_link(ROWS)
    update(link)
    assert link.com.calls == []
    assert link.network.com.Vehicles.calls == [(
        'GetMultipleAttributes',
        ('No', 'Pos', 'Length', 'InQueue', 'Speed', 'Lane', 'VehRoutSta', 'NextLink'),
    )]


def test_vehicles_df_without_vehicles(snapshot):
    link = make_link([])
    update(link)
    snapshot.assert_match('vehicles_df_empty', frame_to_snapshot(link.vehicles_df))


def test_vehicles_of_other_links_are_not_included(snapshot):
    """ほかのリンク（コネクタなど）の車両が混ざっていても，リンク 12 の分だけになる（並びは同じ）。"""
    other = [vehicle(100 + i, 90.0, lane=1, link_id=10012 if i % 2 else 3) for i in range(4)]
    rows = [other[0], ROWS[0], ROWS[1], other[1], ROWS[2], other[2], ROWS[3], ROWS[4], other[3]]
    link = make_link(rows)
    update(link)
    snapshot.assert_match('vehicles_df', frame_to_snapshot(link.vehicles_df))


def test_group_vehicle_rows_by_link_keeps_order():
    rows = [('a', '12-1'), ('b', '3-2'), ('c', '12-2'), ('d', '123-1'), ('e', '12-1')]
    assert groupVehicleRowsByLink(rows, lane_index=1) == {
        12: [('a', '12-1'), ('c', '12-2'), ('e', '12-1')],
        3: [('b', '3-2')],
        123: [('d', '123-1')],
    }


def test_group_vehicle_rows_by_link_without_vehicles():
    assert groupVehicleRowsByLink((), lane_index=1) == {}
