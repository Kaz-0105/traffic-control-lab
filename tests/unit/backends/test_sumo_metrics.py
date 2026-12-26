"""SUMO の車両の動きから Vissim と同じ定義の計測値を作る処理のテスト（SUMO なし）。

1-4-1 の計測点: 流入リンク 5 の 0.1 m（データ収集点 5），コネクタ 10005 の 0.1 m（同 9），
旅行時間計測 1（リンク 5 の 0.01 m -> コネクタ 10005 の 1 m），キューカウンタ 5（リンク 5 の約 199.7 m），
キューカウンタ 11（分岐のリンク 11 の約 49.6 m。上流はコネクタ 10002 を経てリンク 5 の約 144.5 m まで）。
"""
import pytest

from objects.simulator.backends.sumo.demand import PlannedVehicle, RouteChoice, VissimGraph
from objects.simulator.backends.sumo.metrics import VissimMetrics, Window
from tests.unit.backends.test_sumo_conversion import load

STRAIGHT = [5, 10005, 2]
BRANCH = [5, 10002, 11, 10006, 3]


LEVEL_KMH = 36.0  # 10 m/s


@pytest.fixture
def metrics():
    inpx, _, _ = load('1-4-1')
    metrics = VissimMetrics(inpx, VissimGraph(inpx), time_step=2)
    metrics.setLinkSpeeds({link['no']: LEVEL_KMH for link in inpx['links']})
    return metrics


def plan(vehicle_id, links, choices=(), speed_factor=1.0):
    return PlannedVehicle(vehicle_id, 0.0, 'car', list(links), list(choices), speed_factor)


def test_window_reports_last_completed_interval():
    window = Window(2)
    for time, value in [(1, 1), (2, 1), (3, 5), (4, 5)]:
        window.add(time, 'a', value)

    assert window.lastCompleted(1) is None
    assert window.collect(1, ['a'], sum, 0) == {'a': None}
    assert window.collect(3, ['a'], sum, 0) == {'a': 2}  # 窓 (0, 2]
    assert window.collect(4, ['a'], sum, 0) == {'a': 10}  # 窓 (2, 4]


def test_detector_counts_new_vehicle_and_jump_over_connector(metrics):
    metrics.addVehicle(plan(1, STRAIGHT))
    metrics.update(1, [(1, 5, 1, 4.5, 10.0, 4.5)])  # 出発: 5 の 0.1 m を通る
    metrics.update(2, [(1, 5, 1, 195.0, 10.0, 4.5)])
    metrics.update(3, [(1, 2, 1, 5.0, 10.0, 4.5)])  # 1 刻みでコネクタ 10005 を飛び越えた

    assert metrics.detectorCounts(2, [5, 9]) == {5: 1, 9: 0}
    assert metrics.detectorCounts(4, [5, 9]) == {5: 0, 9: 1}
    assert metrics.detectorCounts(1, [5]) == {5: None}


def test_arrived_vehicle_passes_rest_of_last_link(metrics):
    metrics.addVehicle(plan(1, STRAIGHT))
    metrics.update(1, [(1, 2, 1, 150.0, 10.0, 4.5)])
    metrics.update(2, [], arrived_ids=[1])

    assert metrics.detectorCounts(2, [2]) == {2: 1}  # 流出リンク 2 の 199.9 m
    assert metrics.vehicles == {}


def test_delay_is_travel_time_minus_free_flow(metrics):
    metrics.addVehicle(plan(1, STRAIGHT))
    metrics.update(1, [(1, 5, 1, 4.5, 10.0, 4.5)])
    metrics.update(30, [(1, 10005, 1, 5.0, 10.0, 4.5)])
    length_5 = metrics.link_lengths[5]

    expected = (30 - 1) - (length_5 - 0.01 + 1.0) / 10.0
    assert metrics.delays(30, [1]) == {1: pytest.approx(expected)}
    assert metrics.delays(32, [1]) == {1: None}


def test_delay_ideal_time_follows_link_speed_levels(metrics):
    """理想の所要時間は区間ごとの速度の水準で求める（右左折の減速は遅れに数えない。Vissim の減速区間と同じ）"""
    metrics.link_speeds_ms[10005] = 18.0 / 3.6  # 交差点の中のコネクタだけ 5 m/s
    metrics.addVehicle(plan(1, STRAIGHT))
    metrics.update(1, [(1, 5, 1, 4.5, 10.0, 4.5)])
    metrics.update(30, [(1, 10005, 1, 5.0, 10.0, 4.5)])
    length_5 = metrics.link_lengths[5]

    expected = (30 - 1) - ((length_5 - 0.01) / 10.0 + 1.0 / 5.0)
    assert metrics.delays(30, [1]) == {1: pytest.approx(expected)}


def test_delay_ideal_time_uses_vehicle_speed_factor(metrics):
    """希望速度は車線の速度 × speedFactor（SUMO の車両と同じ）"""
    metrics.addVehicle(plan(1, STRAIGHT, speed_factor=1.25))
    metrics.update(1, [(1, 5, 1, 4.5, 10.0, 4.5)])
    metrics.update(30, [(1, 10005, 1, 5.0, 10.0, 4.5)])
    length_5 = metrics.link_lengths[5]

    expected = (30 - 1) - (length_5 - 0.01 + 1.0) / 12.5
    assert metrics.delays(30, [1]) == {1: pytest.approx(expected)}


def test_delay_needs_link_speeds():
    inpx, _, _ = load('1-4-1')
    metrics = VissimMetrics(inpx, VissimGraph(inpx), time_step=2)
    metrics.addVehicle(plan(1, STRAIGHT))
    metrics.update(1, [(1, 5, 1, 4.5, 10.0, 4.5)])
    with pytest.raises(RuntimeError, match='setLinkSpeeds'):
        metrics.update(30, [(1, 10005, 1, 5.0, 10.0, 4.5)])


def test_queue_state_has_hysteresis(metrics):
    metrics.addVehicle(plan(1, STRAIGHT))
    states = []
    for time, speed_kmh in enumerate([20, 4, 8, 11], start=1):
        metrics.update(time, [(1, 5, 1, 150.0, speed_kmh / 3.6, 4.5)])
        states.append(metrics.vehicles[1].in_queue)

    assert states == [False, True, True, False]


def test_queue_length_chains_queued_vehicles_within_max_clear(metrics):
    counter = metrics.queue_counters[5][5][1]  # キューカウンタ 5 の位置
    for vehicle_id in (1, 2, 3):
        metrics.addVehicle(plan(vehicle_id, STRAIGHT))
    # 停止線から 2 m, 9 m, 40 m（9 m の車の後端 13.5 m から 40 m までは 20 m を超える）
    observations = [
        (1, 5, 1, counter - 2.0, 0.0, 4.5),
        (2, 5, 1, counter - 9.0, 0.0, 4.5),
        (3, 5, 1, counter - 40.0, 0.0, 4.5),
    ]
    metrics.update(1, observations)
    metrics.update(2, observations)

    assert metrics.queueLengths(2, [5]) == {5: pytest.approx(13.5)}


def test_queue_reaches_upstream_through_connector(metrics):
    # 分岐のリンク 11 のキューカウンタの上流: コネクタ 10002，リンク 5（コネクタの始点より上流）
    reach = metrics.queue_counters[11]
    links = metrics.graph.links
    assert set(reach) == {11, 10002, 5}
    position_11 = reach[11][1]
    assert reach[10002] == pytest.approx((position_11 - links[10002]['to_pos'], links[10002]['length']))
    assert reach[5] == pytest.approx((position_11 - links[10002]['to_pos'] + links[10002]['length'], links[10002]['from_pos']))

    # 分岐のリンクを埋めて，リンク 5 まで続く列
    offset_5, anchor_5 = reach[5]
    observations = [(number, 11, 1, position_11 - 1.0 - 6.0 * (number - 1), 0.0, 4.5) for number in range(1, 9)]
    observations.append((9, 5, 1, anchor_5 - 1.0, 0.0, 4.5))
    for number, *_ in observations:
        metrics.addVehicle(plan(number, BRANCH))
    metrics.update(1, observations)
    metrics.update(2, observations)

    assert metrics.queueLengths(2, [11]) == {11: pytest.approx(offset_5 + 1.0 + 4.5)}


def test_vehicle_rows_follow_vissim_columns(metrics):
    metrics.addVehicle(plan(1, BRANCH, [RouteChoice(1, 3, 0, 3)]))
    metrics.addVehicle(plan(2, STRAIGHT))
    metrics.update(1, [(1, 11, 1, 10.0, 5.0, 4.5)])

    assert metrics.vehicleRows() == [(1, 10.0, 4.5, False, 18.0, '11-1', '1-3', 10006)]

    metrics.update(2, [(1, 10006, 1, 3.0, 5.0, 4.5)])
    assert metrics.vehicleRows()[0][6] is None  # 行き先に着いたので経路は終わり


def test_vehicle_rows_give_route_ids_to_roads(monkeypatch, metrics):
    """SUMO の車両の行を，Vissim と同じ流れ（Links.fetchVehicleData -> Road.update）に通すと，
    制御器（Max-Pressure など）が読む道路ごとの route_id が経路決定の選択どおりになる。"""
    import tests.fakes.vissim_net as vissim_net
    from objects.simulator.backends.sumo.described_net import DescribedNet
    from objects.simulator.backends.sumo.inpx_topology import describeNetwork
    from tests.unit.backends.test_inpx_topology import read_layout

    monkeypatch.setattr(vissim_net, 'load_fake_net', lambda name: DescribedNet(describeNetwork(read_layout(name))))
    network = vissim_net.make_network('1-4-1', control_method='max_pressure')
    network.buildTopology()

    metrics.addVehicle(plan(1, [5, 10005, 2], [RouteChoice(1, 1, 0, 1)]))
    metrics.addVehicle(plan(2, [5, 10004, 6], [RouteChoice(1, 2, 0, 1)]))
    metrics.addVehicle(plan(3, BRANCH, [RouteChoice(1, 3, 0, 3)]))
    metrics.update(1, [(1, 5, 1, 120.0, 5.0, 4.5), (2, 5, 1, 100.0, 5.0, 4.5), (3, 11, 1, 20.0, 5.0, 4.5)])
    network.vissim.simulator_port.read_all_vehicles = lambda net: tuple(metrics.vehicleRows())

    network.links.fetchVehicleData()
    network.roads.update()
    network.executor.wait()

    decision = network.vehicle_routing_decisions[1]
    road = decision.link.road
    vehicles = road.vehicles_df.set_index('id')
    expected = {number: decision.vehicle_routes[route].get('route_id') for number, route in [(1, 1), (2, 2), (3, 3)]}
    assert vehicles['route_id'].to_dict() == expected
    assert vehicles.loc[3, 'link_id'] == 11


# ----------------------------------------------------------------------
# 境界の扱い（docs/design/sumo-backend.md の M4a 方針 2）
# ----------------------------------------------------------------------
def test_detector_pass_at_window_boundary_belongs_to_ending_window(metrics):
    metrics.addVehicle(plan(1, STRAIGHT))
    metrics.update(1, [(1, 5, 1, 0.05, 10.0, 4.5)])  # まだ 0.1 m を通っていない
    metrics.update(2, [(1, 5, 1, 5.0, 10.0, 4.5)])  # 時刻 2 ちょうどの刻みで通る

    assert metrics.detectorCounts(2, [5]) == {5: 1}  # 窓 (0, 2]
    assert metrics.detectorCounts(4, [5]) == {5: 0}


def test_detector_ignores_vehicle_on_other_lane(metrics):
    metrics.addVehicle(plan(1, STRAIGHT))
    metrics.update(1, [(1, 5, 2, 0.05, 10.0, 4.5)])
    metrics.update(2, [(1, 5, 2, 5.0, 10.0, 4.5)])  # 計測点 5 は 1 車線目

    assert metrics.detectorCounts(2, [5]) == {5: 0}


def test_queue_state_begins_below_5_and_ends_above_10(metrics):
    metrics.addVehicle(plan(1, STRAIGHT))
    states = []
    for time, speed_kmh in enumerate([4, 10, 10.5, 5], start=1):
        metrics.update(time, [(1, 5, 1, 150.0, speed_kmh / 3.6, 4.5)])
        states.append(metrics.vehicles[1].in_queue)

    # 網に入った刻みで 5 km/h 未満なら待ち，10 km/h ちょうどは待ちのまま，5 km/h ちょうどは待ちにならない
    assert states == [True, True, False, False]


def test_queue_ignores_vehicle_whose_front_passed_counter(metrics):
    counter = metrics.queue_counters[5][5][1]
    metrics.addVehicle(plan(1, STRAIGHT))
    metrics.addVehicle(plan(2, STRAIGHT))
    observations = [(1, 5, 1, counter + 1.0, 0.0, 4.5), (2, 5, 1, counter - 3.0, 0.0, 4.5)]
    metrics.update(1, observations)
    metrics.update(2, observations)

    assert metrics.queueLengths(2, [5]) == {5: pytest.approx(3.0 + 4.5)}


def test_queue_is_zero_when_first_queued_vehicle_is_beyond_max_clear(metrics):
    counter = metrics.queue_counters[5][5][1]
    metrics.addVehicle(plan(1, STRAIGHT))
    observations = [(1, 5, 1, counter - 25.0, 0.0, 4.5)]
    metrics.update(1, observations)
    metrics.update(2, observations)

    assert metrics.queueLengths(2, [5]) == {5: 0.0}


def test_queue_length_is_capped_by_max_length(metrics):
    metrics.queue_max_length = 10.0
    counter = metrics.queue_counters[5][5][1]
    metrics.addVehicle(plan(1, STRAIGHT))
    metrics.addVehicle(plan(2, STRAIGHT))
    observations = [(1, 5, 1, counter - 2.0, 0.0, 4.5), (2, 5, 1, counter - 9.0, 0.0, 4.5)]
    metrics.update(1, observations)
    metrics.update(2, observations)

    assert metrics.queueLengths(2, [5]) == {5: 10.0}


def test_queue_joins_vehicles_on_adjacent_lanes(metrics):
    counter = metrics.queue_counters[5][5][1]
    metrics.addVehicle(plan(1, STRAIGHT))
    metrics.addVehicle(plan(2, STRAIGHT))
    observations = [(1, 5, 1, counter - 2.0, 0.0, 4.5), (2, 5, 2, counter - 20.0, 0.0, 4.5)]
    metrics.update(1, observations)
    metrics.update(2, observations)

    assert metrics.queueLengths(2, [5]) == {5: pytest.approx(24.5)}


def test_queue_length_averages_steps_without_queue_as_zero(metrics):
    counter = metrics.queue_counters[5][5][1]
    metrics.addVehicle(plan(1, STRAIGHT))
    metrics.addVehicle(plan(2, STRAIGHT))
    queued = [(1, 5, 1, counter - 2.0, 0.0, 4.5), (2, 5, 1, counter - 9.0, 0.0, 4.5)]
    moving = [(1, 5, 1, counter - 1.0, 15.0, 4.5), (2, 5, 1, counter - 8.0, 15.0, 4.5)]
    metrics.update(1, queued)
    metrics.update(2, moving)

    assert metrics.queueLengths(2, [5]) == {5: pytest.approx(13.5 / 2)}


def test_delay_ignores_vehicle_not_yet_at_end_point(metrics):
    metrics.addVehicle(plan(1, STRAIGHT))
    metrics.update(1, [(1, 5, 1, 4.5, 10.0, 4.5)])  # 旅行時間計測 1 の始点を通る
    metrics.update(2, [(1, 5, 1, 150.0, 0.0, 4.5)])  # 終点（コネクタ 10005 の 1 m）の手前で止まっている

    assert metrics.delays(2, [1]) == {1: None}


def test_arrived_vehicle_completes_its_route(metrics):
    """網から出た車両は経路の終わりまで走ったものとする（SUMO で網から出るのは経路の終わりに着いたときだけ。
    強制移動は切ってある）。最後に見た位置から先の計測点は，出た刻みに通ったものとして数える。"""
    metrics.addVehicle(plan(1, STRAIGHT))
    metrics.update(1, [(1, 5, 1, 4.5, 10.0, 4.5)])
    metrics.update(30, [], arrived_ids=[1])

    assert metrics.detectorCounts(30, [9, 2]) == {9: 1, 2: 1}
    assert metrics.delays(30, [1])[1] == pytest.approx((30 - 1) - (metrics.link_lengths[5] - 0.01 + 1.0) / 10.0)


def test_delay_is_not_negative(metrics):
    metrics.addVehicle(plan(1, STRAIGHT))
    metrics.update(1, [(1, 5, 1, 4.5, 10.0, 4.5)])
    metrics.update(2, [(1, 10005, 1, 5.0, 10.0, 4.5)])  # 理想（約 20 秒）より速い

    assert metrics.delays(2, [1]) == {1: 0.0}
