"""Small port for the simulator operations used by the simulation loop."""

from typing import Protocol
from libs.errors import ErrorCode, SimulatorError, coded_call


# read_all_vehicles が返す列（この順で値を並べる）。位置は m，速度は km/h，
# 車線は "<link>-<index>"，経路は "<routing decision>-<route>"（未決定なら None）。
VEHICLE_COLUMNS = ('id', 'position', 'length', 'in_queue', 'speed', 'lane_id', 'vehicle_route', 'next_link_id')

# Vissim の車両属性（VEHICLE_COLUMNS と同じ順）
VISSIM_VEHICLE_ATTRIBUTES = ('No', 'Pos', 'Length', 'InQueue', 'Speed', 'Lane', 'VehRoutSta', 'NextLink')

# apply_speed_plan で作る希望速度分布の番号（.inpx にある分布と重ならないように 9001 から）
SPEED_DISTRIBUTION_FIRST_KEY = 9001


class SimulatorPort(Protocol):
    """シミュレーターへの操作。

    初期化（道路網の読み取り）は get_network / get_child / read_attributes / get_all で，
    Vissim の COM と同じ形のオブジェクトを辿る。毎ステップの操作は意味で呼ぶ。
    引数の handle は，初期化で読んだオブジェクト（Vissim では COM オブジェクト）。
    """

    # 初期化
    def get_network(self): ...

    def get_child(self, target, child_name: str): ...

    def get_all(self, collection): ...

    def read_attributes(self, collection, attributes: tuple): ...

    # エピソード
    def start_episode(self, seed: int, duration: float, time_step: float) -> None: ...

    def apply_demand(self, inputs, route_ratios) -> None:
        """inputs: [(vehicle_input handle, 台/時)]，route_ratios: [(vehicle_route handle, 相対流量)]"""

    def apply_speed_plan(self, net, plan: dict) -> None:
        """希望速度・右左折の速度・車種の割合（objects/network/speed_plan.py の buildSpeedPlan）を書く"""

    # 毎ステップ
    def read_all_vehicles(self, net) -> tuple:
        """道路網の全車両。VEHICLE_COLUMNS の順の tuple の列（リンクの中では Vissim の Vehs と同じ順）"""

    def read_queue_lengths(self, queue_counters) -> tuple:
        """[(queue counter No, 直近の列長 m)]"""

    def read_delays(self, delay_measurements) -> tuple:
        """[(delay measurement No, 直近の窓の平均遅れ s または None)]"""

    def read_detector_counts(self, data_collection_measurements) -> tuple:
        """[(data collection measurement No, 直近の窓の通過台数 または None)]"""

    def set_signal_group_state(self, signal_group, color: int) -> None: ...

    def get_simulation_time(self) -> float: ...

    def run_until(self, simulation_time: float) -> None: ...

    def stop(self) -> None: ...

    def shutdown(self) -> None: ...


class VissimComAdapter:
    """COM adapter for simulator lifecycle and run control."""

    def __init__(self, vissim_com):
        self._vissim = vissim_com
        self._previous_runs = set()

    @property
    def _simulation(self):
        # LoadNet の前に取った Simulation は使えなくなるので，使うたびに取り直す
        return self._vissim.Simulation

    def load(self, network_path: str, layout_path: str) -> None:
        coded_call(ErrorCode.VISSIM_LOAD_NETWORK, f'Vissim network file load failed: {network_path}', self._vissim.LoadNet, network_path)
        coded_call(ErrorCode.VISSIM_LOAD_LAYOUT, f'Vissim layout file load failed: {layout_path}', self._vissim.LoadLayout, layout_path)

    def enable_quick_mode(self) -> None:
        coded_call(ErrorCode.VISSIM_CONFIGURE, 'Vissim quick mode setup failed', self._vissim.Graphics.SetAttValue, 'QuickMode', True)

    def configure_run(self, seed: int, simulation_period: float) -> None:
        self._previous_runs = self._run_numbers()
        coded_call(ErrorCode.VISSIM_CONFIGURE, 'Vissim run parameters setup failed', self.configure, 'RandSeed', seed)
        coded_call(ErrorCode.VISSIM_CONFIGURE, 'Vissim run parameters setup failed', self.configure, 'SimPeriod', simulation_period)
        coded_call(ErrorCode.VISSIM_CONFIGURE, 'Vissim run parameters setup failed', self.configure, 'UseAllCores', True)
        coded_call(ErrorCode.VISSIM_CONFIGURE, 'Vissim run parameters setup failed', self.configure, 'UseMaxSimSpeed', True)

    def configure_evaluation(self, simulation_period: float, time_step: float) -> None:
        evaluation = self._vissim.Evaluation
        for prefix in ('Delays', 'Queues', 'DataColl'):
            coded_call(ErrorCode.VISSIM_CONFIGURE, f'Vissim evaluation setup failed: {prefix}', evaluation.SetAttValue, f'{prefix}CollectData', True)
            coded_call(ErrorCode.VISSIM_CONFIGURE, f'Vissim evaluation setup failed: {prefix}', evaluation.SetAttValue, f'{prefix}FromTime', 0)
            coded_call(ErrorCode.VISSIM_CONFIGURE, f'Vissim evaluation setup failed: {prefix}', evaluation.SetAttValue, f'{prefix}ToTime', simulation_period)
            coded_call(ErrorCode.VISSIM_CONFIGURE, f'Vissim evaluation setup failed: {prefix}', evaluation.SetAttValue, f'{prefix}Interval', time_step)

    def read_attributes(self, collection, attributes: tuple):
        return coded_call(ErrorCode.VISSIM_READ, f'Vissim collection read failed: {attributes}', collection.GetMultipleAttributes, attributes)

    def start_episode(self, seed: int, duration: float, time_step: float) -> None:
        self.configure_run(seed, duration)
        self.configure_evaluation(duration, time_step)

    def apply_demand(self, inputs, route_ratios) -> None:
        for vehicle_input, volume in inputs:
            self._set_attribute(vehicle_input, 'Volume(1)', volume)
        for vehicle_route, ratio in route_ratios:
            self._set_attribute(vehicle_route, 'RelFlow(1)', ratio)

    def apply_speed_plan(self, net, plan: dict) -> None:
        # 同じ速度の区間（0.1 km/h に丸める）は 1 つの分布にまとめ，番号は毎回同じ順に振る
        keys = {}

        def distributionKey(speed):
            speed = (round(speed[0], 1), round(speed[1], 1))
            if speed not in keys:
                keys[speed] = SPEED_DISTRIBUTION_FIRST_KEY + len(keys)
                self._write_desired_speed_distribution(net, keys[speed], *speed)
            return keys[speed]

        entry_key = distributionKey(plan['entry_speed'])
        shares = {row['vissim_vehicle_type']: row['share'] for row in plan['vehicle_mix']}
        for composition in self.get_all(self.get_child(net, 'VehicleCompositions')):
            flows = self.get_all(self.get_child(composition, 'VehCompRelFlows'))
            vehicle_types = [int(self._read_attribute(flow, 'VehType')) for flow in flows]
            if sorted(vehicle_types) != sorted(shares):
                raise SimulatorError(
                    ErrorCode.VISSIM_WRITE,
                    f'Vehicle types in the composition {sorted(vehicle_types)} differ from config/meta/vehicles.csv {sorted(shares)}',
                )
            for flow, vehicle_type in zip(flows, vehicle_types):
                self._set_attribute(flow, 'DesSpeedDistr', entry_key)
                self._set_attribute(flow, 'RelFlow', shares[vehicle_type])

        for collection_name, plan_key in (('DesSpeedDecisions', 'desired_speed_decisions'), ('ReducedSpeedAreas', 'reduced_speed_areas')):
            collection = self.get_child(net, collection_name)
            for number, item in plan[plan_key].items():
                element = coded_call(ErrorCode.VISSIM_LOOKUP, f'Vissim object lookup failed: {collection_name} {number}', collection.ItemByKey, number)
                key = distributionKey(item['speed'])
                for vehicle_class in item['vehicle_classes']:
                    self._set_attribute(element, f'DesSpeedDistr({vehicle_class})', key)

    def _write_desired_speed_distribution(self, net, key, lower, upper):
        """[lower, upper] km/h の一様分布を番号 key に書く（なければ作る）。

        COM のメソッド名と引数は Vissim 2021 で確かめる（docs/todo/lab-verification.md）。
        """
        distributions = self.get_child(net, 'DesSpeedDistributions')
        message = f'Vissim desired speed distribution write failed: {key}'
        if coded_call(ErrorCode.VISSIM_WRITE, message, distributions.ItemKeyExists, key):
            distribution = coded_call(ErrorCode.VISSIM_LOOKUP, message, distributions.ItemByKey, key)
        else:
            distribution = coded_call(ErrorCode.VISSIM_WRITE, message, distributions.AddDesSpeedDistribution, key, ())
        points = self.get_child(distribution, 'SpeedDistrDatPts')
        old_points = tuple(self.get_all(points))
        # 点が 2 つより少なくならないよう，先に新しい点を足してから古い点を消す
        coded_call(ErrorCode.VISSIM_WRITE, message, points.AddSpeedDistributionDataPoint, 0, lower, 0.0)
        coded_call(ErrorCode.VISSIM_WRITE, message, points.AddSpeedDistributionDataPoint, 0, upper, 1.0)
        for point in old_points:
            coded_call(ErrorCode.VISSIM_WRITE, message, points.RemoveSpeedDistributionDataPoint, point)
        self._set_attribute(distribution, 'Name', f'{lower:g}-{upper:g} km/h (simulation.traffic)')

    def _read_attribute(self, target, attribute: str):
        return coded_call(ErrorCode.VISSIM_READ, f'Vissim attribute read failed: {attribute}', target.AttValue, attribute)

    def read_all_vehicles(self, net) -> tuple:
        return coded_call(
            ErrorCode.VISSIM_READ, f'Vissim vehicle read failed: {VISSIM_VEHICLE_ATTRIBUTES}',
            net.Vehicles.GetMultipleAttributes, VISSIM_VEHICLE_ATTRIBUTES,
        )

    def read_queue_lengths(self, queue_counters) -> tuple:
        return self.read_attributes(queue_counters, ('No', 'QLen(Current, Last)'))

    def read_delays(self, delay_measurements) -> tuple:
        return self.read_attributes(delay_measurements, ('No', 'VehDelay(Current, Last, All)'))

    def read_detector_counts(self, data_collection_measurements) -> tuple:
        return self.read_attributes(data_collection_measurements, ('No', 'Vehs(Current, Last, All)'))

    def set_signal_group_state(self, signal_group, color: int) -> None:
        self._set_attribute(signal_group, 'SigState', color)

    def get_child(self, target, child_name: str):
        return coded_call(ErrorCode.VISSIM_LOOKUP, f'Vissim object lookup failed: {child_name}', getattr, target, child_name)

    def get_all(self, collection):
        return coded_call(ErrorCode.VISSIM_READ, 'Vissim collection enumeration failed', collection.GetAll)

    def get_network(self):
        return coded_call(ErrorCode.VISSIM_LOOKUP, 'Vissim network object lookup failed', lambda: self._vissim.Net)

    def _set_attribute(self, target, attribute: str, value) -> None:
        coded_call(ErrorCode.VISSIM_WRITE, f'Vissim attribute write failed: {attribute}', target.SetAttValue, attribute, value)

    def _run_numbers(self):
        runs = self.get_child(self.get_network(), 'SimulationRuns')
        return {number for (number,) in self.read_attributes(runs, ('No',))}

    def stop(self) -> None:
        coded_call(ErrorCode.VISSIM_RUN, 'Vissim simulation stop failed', self._simulation.Stop)
        # KEEPALL でも保存済みの中間回だけを破棄する。開始前の履歴には触れない。
        added = self._run_numbers() - self._previous_runs
        if len(added) == 1:
            runs = self.get_child(self.get_network(), 'SimulationRuns')
            run = coded_call(ErrorCode.VISSIM_LOOKUP, 'Simulation run lookup failed', runs.ItemByKey, added.pop())
            coded_call(ErrorCode.VISSIM_CONFIGURE, 'Simulation result cleanup failed', runs.RemoveSimulationRun, run)

    def shutdown(self) -> None:
        coded_call(ErrorCode.VISSIM_CONFIGURE, 'Vissim shutdown failed', self._vissim.Exit)

    def get_simulation_time(self) -> float:
        return coded_call(ErrorCode.VISSIM_READ, 'Vissim simulation clock read failed', self._simulation.AttValue, 'SimSec')

    def configure(self, attribute: str, value) -> None:
        coded_call(ErrorCode.VISSIM_CONFIGURE, f'Vissim simulation setting failed: {attribute}', self._simulation.SetAttValue, attribute, value)

    def run_until(self, simulation_time: float) -> None:
        coded_call(ErrorCode.VISSIM_CONFIGURE, f'Vissim stop time setup failed: {simulation_time}', self.configure, 'SimBreakAt', simulation_time)
        coded_call(ErrorCode.VISSIM_RUN, f'Vissim failed while running to {simulation_time}', self._simulation.RunContinuous)


class FakeAdapter:
    """In-memory simulator port for tests that do not need Vissim.

    ハンドルは tests/fakes/vissim_com.py の偽の COM オブジェクトで，Vissim と同じ属性名で答える。
    """

    def __init__(self, simulation_time: float = 0.0, network=None):
        self.simulation_time = simulation_time
        self.network = network
        self.calls = []
        self.settings = {}
        self.evaluation_settings = {}
        self.signal_states = []
        self.closed = False
        self.speed_plan = None

    def get_simulation_time(self) -> float:
        return self.simulation_time

    def start_episode(self, seed: int, duration: float, time_step: float) -> None:
        self.settings.update({'RandSeed': seed, 'SimPeriod': duration})
        self.evaluation_settings.update({'ToTime': duration, 'Interval': time_step})

    def apply_demand(self, inputs, route_ratios) -> None:
        for vehicle_input, volume in inputs:
            self.calls.append(('apply_demand', 'Volume(1)', volume))
            vehicle_input.SetAttValue('Volume(1)', volume)
        for vehicle_route, ratio in route_ratios:
            self.calls.append(('apply_demand', 'RelFlow(1)', ratio))
            vehicle_route.SetAttValue('RelFlow(1)', ratio)

    def apply_speed_plan(self, net, plan: dict) -> None:
        self.calls.append(('apply_speed_plan',))
        self.speed_plan = plan

    def read_attributes(self, collection, attributes: tuple):
        self.calls.append(('read_attributes', tuple(attributes)))
        return collection.GetMultipleAttributes(attributes)

    def read_all_vehicles(self, net) -> tuple:
        self.calls.append(('read_all_vehicles',))
        return net.Vehicles.GetMultipleAttributes(VISSIM_VEHICLE_ATTRIBUTES)

    def read_queue_lengths(self, queue_counters) -> tuple:
        return self.read_attributes(queue_counters, ('No', 'QLen(Current, Last)'))

    def read_delays(self, delay_measurements) -> tuple:
        return self.read_attributes(delay_measurements, ('No', 'VehDelay(Current, Last, All)'))

    def read_detector_counts(self, data_collection_measurements) -> tuple:
        return self.read_attributes(data_collection_measurements, ('No', 'Vehs(Current, Last, All)'))

    def get_child(self, target, child_name: str):
        self.calls.append(('get_child', child_name))
        return getattr(target, child_name)

    def get_all(self, collection):
        self.calls.append(('get_all',))
        return collection.GetAll()

    def get_network(self):
        return self.network

    def set_signal_group_state(self, signal_group, color: int) -> None:
        self.signal_states.append((signal_group, color))
        signal_group.SetAttValue('SigState', color)

    def run_until(self, simulation_time: float) -> None:
        self.simulation_time = simulation_time

    def stop(self) -> None:
        self.simulation_time = 0.0

    def shutdown(self) -> None:
        self.closed = True
