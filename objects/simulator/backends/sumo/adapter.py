"""SUMO（TraCI / libsumo）のポート（docs/design/sumo-backend.md 4.2）。

- 道路網: .inpx から作った道路網の記述（DescribedNet）を返す。ハンドルは Vissim の番号を持つ（D1・D3）。
- 需要: apply_demand で受け取った流入量と右左折率から，最初に run_until を呼んだときに車両を作って SUMO を起動する。
  （Vissim._activate では start_episode の後に apply_demand が来るため）
- 信号: set_signal_group_state で色を予約し，次の run_until の前に交差点ごとの状態文字列を一括で書く（D5）。
- 時刻: 内部刻み（step_length_seconds）で進め，刻みごとに車両の位置を Vissim の座標に直して計測値を集計する（D6・D7）。
"""
import random
import shutil
import tempfile
from pathlib import Path

from objects.simulator.backends.sumo.conversion import ConversionError, convertLayout, sumoBinary, sumoHome
from objects.simulator.backends.sumo.demand import VissimGraph, planVehicles, writeRoutes
from objects.simulator.backends.sumo.described_net import DescribedNet
from objects.simulator.backends.sumo.metrics import VissimMetrics
from objects.simulator.backends.sumo.positions import LanePositionMap

RED = 1
GREEN = 3
UNSIGNALLED = 'O'

# 車種の分類（Vissim の vehicleType の category） -> SUMO の vType の ID
VEHICLE_TYPE_IDS = {'CAR': 'car', 'HGV': 'hgv'}


def signalState(signal, group_colors):
    """交差点の状態文字列（linkIndex の順）。

    group_colors: {グループ番号: 色（RED / GREEN）}。予約のないグループは赤。
    青の進路が，同時に青の進路に譲る関係なら 'g'（譲る青），そうでなければ 'G'。信号灯器のない進路は 'O'。
    """
    states = [UNSIGNALLED] * signal['num_links']
    green = set()
    for group, indices in signal['groups'].items():
        is_green = group_colors.get(group, RED) == GREEN
        for index in indices:
            states[index] = 'G' if is_green else 'r'
            if is_green:
                green.add(index)
    for index in green:
        if any(other in green for other in signal['yields_to'].get(index, [])):
            states[index] = 'g'
    return ''.join(states)


def vehicleTypeDefinitions(settings):
    # speedFactor は車両ごとに .rou.xml に書く（docs/design/unify-speed-settings.md）
    return {type_id: dict(settings['vehicle_types'][category]) for category, type_id in VEHICLE_TYPE_IDS.items()}


def laneLevels(mapping, link_levels):
    """SUMO の lane ID -> 速度の水準（km/h）。

    道路のリンク（分割された edge の車線とつなぎ目）はそのリンクの水準，
    コネクタ（交差点内の車線）はそのコネクタの水準。
    """
    lanes_of_edge = {}
    for lane_id in mapping['lane_lengths']:
        lanes_of_edge.setdefault(lane_id.rsplit('_', 1)[0], []).append(lane_id)
    levels = {}
    for link_no, link in mapping['links'].items():
        for edge_id in link['edges']:
            for lane_id in lanes_of_edge.get(edge_id, []):
                levels[lane_id] = link_levels[link_no]
        for joint in link['joints']:
            for chain in joint.values():
                for lane_id in chain:
                    levels[lane_id] = link_levels[link_no]
    for link_no, connector in mapping['connectors'].items():
        for lane in connector['lanes']:
            for lane_id in lane['via']:
                levels[lane_id] = link_levels[link_no]
    return levels


class SumoTraciAdapter:
    def __init__(self, conversion, settings, connect=None):
        self.conversion = conversion
        self.settings = settings
        self.inpx = conversion['inpx']
        self.mapping = conversion['mapping']
        self.net = DescribedNet(conversion['description'])
        self.graph = VissimGraph(self.inpx)
        self.positions = LanePositionMap(self.mapping)
        self.speed_plan = None  # apply_speed_plan で受け取る（希望速度・車線の速度・遅れの理想の所要時間）
        self.step_length = float(settings['step_length_seconds'])
        self._connect = connect or self._connectSumo
        self.work_dir = Path(tempfile.mkdtemp(prefix='sumo_backend_'))

        self.connection = None
        self.time = 0.0
        self.seed = 0
        self.duration = 0.0
        self.metrics = None
        self.inputs = {}
        self.route_ratios = {}
        self.group_colors = {}  # 信号制御器 -> {グループ: 色}
        self.written_states = {}  # 信号制御器 -> 最後に書いた状態文字列
        self.signal_log = []  # 実際に SUMO に書いた状態 [(時刻, 信号制御器, 状態文字列)]。要求した色は SignalGroup が記録する
        self.statistics = self._emptyStatistics()

    @staticmethod
    def _emptyStatistics():
        return {'departed': 0, 'arrived': 0, 'teleports': 0, 'collisions': 0}

    # ------------------------------------------------------------------
    # 初期化（道路網の記述を Vissim の Net と同じ形で辿る）
    # ------------------------------------------------------------------
    def get_network(self):
        return self.net

    def get_child(self, target, child_name: str):
        return getattr(target, child_name)

    def get_all(self, collection):
        return collection.GetAll()

    def read_attributes(self, collection, attributes: tuple):
        return collection.GetMultipleAttributes(attributes)

    # ------------------------------------------------------------------
    # エピソード
    # ------------------------------------------------------------------
    def start_episode(self, seed: int, duration: float, time_step: float) -> None:
        if self.connection is not None:
            raise RuntimeError('SUMO is still running. Call stop() before starting the next episode.')
        self.seed = int(seed)
        self.duration = float(duration)
        if round(time_step / self.step_length, 9) % 1 != 0:
            raise ValueError(f'time_step {time_step} must be a multiple of step_length {self.step_length}')
        self.metrics = VissimMetrics(self.inpx, self.graph, time_step)
        self.statistics = self._emptyStatistics()

    def apply_demand(self, inputs, route_ratios) -> None:
        self.inputs = {vehicle_input.attributes['Link\\No']: volume for vehicle_input, volume in inputs}
        self.route_ratios = {
            (vehicle_route.parent.no, vehicle_route.no): ratio for vehicle_route, ratio in route_ratios
        }

    def apply_speed_plan(self, net, plan) -> None:
        # 車種の割合と speedFactor は需要を作るとき，車線の速度は起動したときに使う
        self.speed_plan = plan

    def _start(self):
        if self.speed_plan is None:
            raise RuntimeError('Call apply_speed_plan() before the first run_until().')
        rng = random.Random(self.seed)
        vehicles = planVehicles(
            self.inpx, self.inputs, self.route_ratios, self.duration, rng, VEHICLE_TYPE_IDS,
            self.speed_plan['vehicle_mix'], self.speed_plan['speed_factor'],
        )
        self.planned = {str(vehicle.id): vehicle for vehicle in vehicles}
        self.metrics.setLinkSpeeds(self.speed_plan['link_levels'])
        routes_path = self.work_dir / 'routes.rou.xml'
        writeRoutes(routes_path, vehicles, self.graph, self.mapping, vehicleTypeDefinitions(self.settings))
        command = [
            'sumo-gui' if self.settings['gui'] else 'sumo',
            '-n', str(self.conversion['net']), '-r', str(routes_path),
            '--step-length', str(self.step_length),
            '--seed', str(self.seed),
            '--time-to-teleport', str(self.settings['teleport_seconds']),
            '--collision.action', 'warn',
            '--collision.check-junctions', 'true',
            '--no-step-log', 'true',
            '--duration-log.disable', 'true',
        ]
        self.connection = self._connect(command)
        self.time = float(self.connection.simulation.getTime())
        # 車線の速度を速度の計画にする（netconvert が決めた右左折の速度は使わない）
        for lane_id, level in sorted(laneLevels(self.mapping, self.speed_plan['link_levels']).items()):
            self.connection.lane.setMaxSpeed(lane_id, level / 3.6)
        # 制御を始めるまでは全赤（netconvert が作った信号プログラムは使わない）
        for controller_no in self.mapping['signals']:
            self.group_colors.setdefault(controller_no, {})
        self._writeSignals()

    def _connectSumo(self, command):
        # 実行ファイルの場所は，本物の SUMO につなぐときだけ探す（SUMO なしでも単体テストが通るように）
        command = [sumoBinary(command[0]), *command[1:]]
        if self.settings['interface'] == 'libsumo':
            import libsumo
            libsumo.start(command)
            return libsumo
        import traci
        label = f'sumo_backend_{id(self)}'
        traci.start(command, label=label)
        return traci.getConnection(label)

    def summary(self):
        """エピソードの収支（出発・到着・網内・強制移動・衝突）と，コネクタごとの通過台数"""
        statistics = dict(self.statistics)
        statistics['remaining'] = len(self.metrics.vehicles) if self.metrics is not None else 0
        statistics['connector_passes'] = dict(self.metrics.connector_passes) if self.metrics is not None else {}
        return statistics

    def _report(self):
        summary = self.summary()
        connectors = summary.pop('connector_passes')
        used = sum(1 for count in connectors.values() if count > 0)
        print(f"sumo: {summary}, connectors used {used}/{len(self.mapping['connectors'])}")

    def stop(self) -> None:
        if self.connection is not None:
            self._report()
        self._close()
        self.time = 0.0
        self.group_colors = {}
        self.written_states = {}
        self.signal_log = []
        if self.metrics is not None:
            self.metrics.reset()

    def shutdown(self) -> None:
        if self.connection is not None:
            self._report()
        self._close()
        shutil.rmtree(self.work_dir, ignore_errors=True)

    def _close(self):
        if self.connection is not None:
            try:
                self.connection.close()
            finally:
                self.connection = None

    # ------------------------------------------------------------------
    # 時刻
    # ------------------------------------------------------------------
    def get_simulation_time(self) -> float:
        return self.time

    def run_until(self, simulation_time: float) -> None:
        if self.connection is None:
            self._start()
        self._writeSignals()
        while self.time < simulation_time - 1e-9:
            self.connection.simulationStep()
            self.time = float(self.connection.simulation.getTime())
            self._observe()

    def _observe(self):
        connection = self.connection
        simulation = connection.simulation
        import traci.constants as tc
        variables = (tc.VAR_LANE_ID, tc.VAR_LANEPOSITION, tc.VAR_SPEED, tc.VAR_LENGTH)
        for vehicle_id in simulation.getDepartedIDList():
            connection.vehicle.subscribe(vehicle_id, variables)
            self.metrics.addVehicle(self.planned[vehicle_id])
        arrived = [int(vehicle_id) for vehicle_id in simulation.getArrivedIDList()]
        self.statistics['departed'] += simulation.getDepartedNumber()
        self.statistics['arrived'] += simulation.getArrivedNumber()
        self.statistics['teleports'] += simulation.getStartingTeleportNumber()
        self.statistics['collisions'] += simulation.getCollidingVehiclesNumber()

        observations = []
        for vehicle_id, values in connection.vehicle.getAllSubscriptionResults().items():
            if not values:
                continue
            position = self.positions.toVissim(values[tc.VAR_LANE_ID], values[tc.VAR_LANEPOSITION])
            if position is None:
                continue
            link_no, lane, link_position = position
            observations.append((int(vehicle_id), link_no, lane, link_position, values[tc.VAR_SPEED], values[tc.VAR_LENGTH]))
        self.metrics.update(self.time, observations, arrived)

    # ------------------------------------------------------------------
    # 信号
    # ------------------------------------------------------------------
    def set_signal_group_state(self, signal_group, color: int) -> None:
        controller_no = signal_group.parent.no
        self.group_colors.setdefault(controller_no, {})[signal_group.no] = color

    def _writeSignals(self):
        if self.connection is None:
            return
        for controller_no, signal in self.mapping['signals'].items():
            state = signalState(signal, self.group_colors.get(controller_no, {}))
            if self.written_states.get(controller_no) != state:
                self.connection.trafficlight.setRedYellowGreenState(signal['tl'], state)
                self.written_states[controller_no] = state
                self.signal_log.append((self.time, controller_no, state))

    # ------------------------------------------------------------------
    # 読み出し
    # ------------------------------------------------------------------
    def read_all_vehicles(self, net) -> tuple:
        if self.metrics is None:
            return ()
        return tuple(self.metrics.vehicleRows())

    def read_queue_lengths(self, queue_counters) -> tuple:
        values = self.metrics.queueLengths(self.time, queue_counters.numbers)
        return tuple((number, values[number]) for number in queue_counters.numbers)

    def read_delays(self, delay_measurements) -> tuple:
        values = self.metrics.delays(self.time, delay_measurements.numbers)
        return tuple((number, values[number]) for number in delay_measurements.numbers)

    def read_detector_counts(self, data_collection_measurements) -> tuple:
        values = self.metrics.detectorCounts(self.time, data_collection_measurements.numbers)
        return tuple((number, values[number]) for number in data_collection_measurements.numbers)


def createSumoPort(vissim):
    """Vissim（起動役）の設定から，SUMO のポートを作る。変換はキャッシュがなければここで行う。"""
    config = vissim.config
    settings = config.get('simulator_info')['sumo']
    root_dir_path = Path(vissim.root_dir_path)
    sumoHome()  # SUMO が入っていなければここで止める
    conversion = convertLayout(vissim.layout_dir_path, root_dir_path / settings['cache_dir'], root_dir_path)
    conflicts = conversion['record']['phase_conflicts']
    if conflicts:
        raise ConversionError(
            f"{vissim.layout_dir_path.name}: 現示の競合が {len(conflicts)} 件ある（{conversion['dir'] / 'record.json'}）"
        )
    return SumoTraciAdapter(conversion, settings)
