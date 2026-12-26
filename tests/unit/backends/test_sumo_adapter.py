"""SUMO のポートのうち，SUMO を起動せずに確かめられる部分のテスト。"""
import pytest

from config.config import DEFAULT_SUMO_SETTINGS
from objects.simulator.backends.sumo.adapter import GREEN, RED, SumoTraciAdapter, signalState
from objects.simulator.backends.sumo.described_net import DescribedNet
from objects.simulator.backends.sumo.inpx_topology import describeNetwork
from objects.network.speed_plan import buildSpeedPlan, normalizeTrafficSettings, readVehicleMix
from tests.unit.backends.test_sumo_conversion import ROOT_DIR_PATH, SUMO_FIXTURE_DIR_PATH, load
from tests.unit.network.test_speed_plan import layout_inputs

SIGNAL = {
    'num_links': 4,
    'groups': {1: [0], 2: [1], 3: [2]},
    'yields_to': {0: [], 1: [0], 2: [3]},
}


def test_signal_state_is_red_without_request_and_open_without_head():
    assert signalState(SIGNAL, {}) == 'rrrO'


def test_green_yields_only_to_another_green():
    assert signalState(SIGNAL, {1: GREEN, 2: GREEN}) == 'Ggr' + 'O'
    assert signalState(SIGNAL, {2: GREEN}) == 'rGrO'
    assert signalState(SIGNAL, {3: GREEN, 1: RED}) == 'rrGO'  # 3 が譲る相手は信号のない進路（青の扱いにしない）


class FakeConnection:
    def __init__(self):
        self.states = []
        self.lane_speeds = {}
        self.trafficlight = self
        self.simulation = self
        self.lane = self

    def setMaxSpeed(self, lane_id, speed):
        self.lane_speeds[lane_id] = speed

    def setRedYellowGreenState(self, tl, state):
        self.states.append((tl, state))

    def getTime(self):
        return 0.0

    def close(self):
        pass


@pytest.fixture
def adapter(tmp_path):
    inpx, _, mapping = load('1-4-1')
    conversion = {
        'inpx': inpx, 'mapping': mapping, 'description': describeNetwork(inpx),
        'net': SUMO_FIXTURE_DIR_PATH / '1-4-1.net.xml',
    }
    connection = FakeConnection()
    port = SumoTraciAdapter(conversion, DEFAULT_SUMO_SETTINGS, connect=lambda command: connection)
    port.fake = connection
    _, roads_df, road_link_tags_df = layout_inputs('1-4-1')
    port.apply_speed_plan(port.get_network(), buildSpeedPlan(
        inpx, roads_df, road_link_tags_df, normalizeTrafficSettings(None),
        readVehicleMix(ROOT_DIR_PATH / 'config' / 'meta' / 'vehicles.csv'),
    ))
    yield port
    port.shutdown()


def test_network_is_described_net(adapter):
    assert isinstance(adapter.get_network(), DescribedNet)
    assert adapter.get_simulation_time() == 0.0


def test_demand_uses_vissim_numbers(adapter):
    net = adapter.get_network()
    inputs = [(element, 800) for element in net.VehicleInputs.GetAll()]
    routes = [(route, route.no) for decision in net.VehicleRoutingDecisionsStatic.GetAll() for route in decision.VehRoutSta.GetAll()]

    adapter.apply_demand(inputs, routes)

    assert adapter.inputs == {5: 800, 4: 800, 8: 800, 1: 800}
    assert adapter.route_ratios[(1, 3)] == 3


def test_signals_are_written_once_per_change(adapter):
    net = adapter.get_network()
    adapter.start_episode(1, 10, 2)
    adapter.apply_demand([], [])
    adapter._start()
    group_1 = net.SignalControllers.GetAll()[0].SGs.GetAll()[0]

    adapter.set_signal_group_state(group_1, GREEN)
    adapter._writeSignals()
    adapter._writeSignals()

    # 起動時の全赤と，グループ 1（linkIndex 10）を青にした状態の 2 回だけ
    assert [state for _, state in adapter.fake.states] == ['r' * 12, 'r' * 10 + 'G' + 'r']
    assert adapter.signal_log == [(0.0, 1, 'r' * 12), (0.0, 1, 'r' * 10 + 'G' + 'r')]


def test_time_step_must_be_multiple_of_internal_step(adapter):
    with pytest.raises(ValueError, match='multiple'):
        adapter.start_episode(1, 10, 1.5)


def test_stop_clears_episode_state(adapter):
    from objects.simulator.backends.sumo.demand import PlannedVehicle

    net = adapter.get_network()
    adapter.start_episode(1, 10, 2)
    adapter.apply_demand([], [])
    adapter._start()
    adapter.set_signal_group_state(net.SignalControllers.GetAll()[0].SGs.GetAll()[0], GREEN)
    adapter.metrics.addVehicle(PlannedVehicle(1, 0.0, 'car', [5, 10005, 2]))
    adapter.time = 8.0

    adapter.stop()

    assert adapter.connection is None
    assert adapter.get_simulation_time() == 0.0
    assert adapter.metrics.vehicles == {}
    assert adapter.group_colors == {} and adapter.written_states == {} and adapter.signal_log == []
    adapter.start_episode(2, 10, 2)  # 次のエピソードを始められる


def test_lane_speeds_follow_speed_plan(adapter):
    adapter.start_episode(1, 10, 2)
    adapter.apply_demand([], [])
    adapter._start()

    speeds = adapter.fake.lane_speeds
    levels = adapter.speed_plan['link_levels']
    mapping = adapter.mapping
    # 道路のリンク（分割された edge の車線と，そのつなぎ目）は max_speed
    for edge_id in mapping['links'][5]['edges']:
        lanes = [lane for lane in mapping['lane_lengths'] if lane.rsplit('_', 1)[0] == edge_id]
        assert lanes and all(speeds[lane] == pytest.approx(60 / 3.6) for lane in lanes)
    # 減速区間のあるコネクタの交差点内の車線は右左折の速度
    via = [lane for item in mapping['connectors'][10005]['lanes'] for lane in item['via']]
    assert via and all(speeds[lane] == pytest.approx(levels[10005] / 3.6) for lane in via)
    assert levels[10005] < 60
    # 使っている車線はすべて書く
    assert set(speeds) == set(mapping['lane_lengths'])


def test_vehicle_types_do_not_set_speed_factor(adapter, tmp_path):
    net = adapter.get_network()
    adapter.start_episode(1, 60, 2)
    adapter.apply_demand(
        [(element, 800) for element in net.VehicleInputs.GetAll()],
        [(route, 1.0) for decision in net.VehicleRoutingDecisionsStatic.GetAll() for route in decision.VehRoutSta.GetAll()],
    )
    adapter._start()

    text = (adapter.work_dir / 'routes.rou.xml').read_text(encoding='utf-8')
    vtypes = [line for line in text.splitlines() if '<vType' in line]
    assert len(vtypes) == 2 and not any('speedFactor' in line for line in vtypes)
    assert 'speedFactor=' in text


def test_start_needs_speed_plan(tmp_path):
    inpx, _, mapping = load('1-4-1')
    conversion = {
        'inpx': inpx, 'mapping': mapping, 'description': describeNetwork(inpx),
        'net': SUMO_FIXTURE_DIR_PATH / '1-4-1.net.xml',
    }
    port = SumoTraciAdapter(conversion, DEFAULT_SUMO_SETTINGS, connect=lambda command: FakeConnection())
    port.start_episode(1, 10, 2)
    port.apply_demand([], [])
    with pytest.raises(RuntimeError, match='apply_speed_plan'):
        port._start()
    port.shutdown()


def test_start_gives_link_levels_to_metrics(adapter):
    """遅れの理想の所要時間は，SUMO の車線の速度と同じ速度の水準で求める"""
    adapter.start_episode(1, 10, 2)
    adapter.apply_demand([], [])
    adapter._start()

    levels = adapter.speed_plan['link_levels']
    assert adapter.metrics.link_speeds_ms == pytest.approx({link_no: level / 3.6 for link_no, level in levels.items()})
    assert len(set(levels.values())) > 1  # 右左折のコネクタは道路より遅い
