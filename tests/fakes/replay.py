"""記録したステップごとの値（車両・待ち行列長・遅れ・通過台数）を返す偽のシミュレーター。

記録の形式（JSON）:

    {
      "layout_name": "1-4-1",
      "time_step": 1,
      "steps": [
        {"time": 0,
         "vehicles": [[id, position, length, in_queue, speed, lane_id, vehicle_route, next_link_id], ...],
         "queue_lengths": [[No, 長さ m], ...],
         "delays": [[No, 平均遅れ s または null], ...],
         "detector_counts": [[No, 台数 または null], ...]},
        ...
      ]
    }

steps は最初の Network.update() で読む値から time_step ごとに並べる。合成データは時刻 0 から，
Vissim で記録したデータは時刻 1 から始まる（Simulation.run が最初に 1 秒進めるため）。
単位はポートの毎ステップの読み取り（read_all_vehicles / read_queue_lengths / read_delays /
read_detector_counts）と同じ。車両の列の順は `VISSIM_VEHICLE_ATTRIBUTES` と同じ。
"""
import json
from pathlib import Path

from objects.simulator.simulator_port import VISSIM_VEHICLE_ATTRIBUTES, FakeAdapter

REPLAY_DIR_PATH = Path(__file__).resolve().parents[1] / 'fixtures' / 'replay'

# 記録の車両の列
VEHICLE_ATTRIBUTES = VISSIM_VEHICLE_ATTRIBUTES

# Network.update() が毎ステップ呼ぶポートの読み取り → 記録のキー
STEP_READ_MAP = {
    'read_all_vehicles': 'vehicles',
    'read_queue_lengths': 'queue_lengths',
    'read_delays': 'delays',
    'read_detector_counts': 'detector_counts',
}


def load_replay(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def load_replay_fixture(name):
    """tests/fixtures/replay/<name>.json を読む。"""
    return load_replay(REPLAY_DIR_PATH / f"{name}.json")


def make_replay_network(replay, control_method):
    """記録の道路網で，ReplayAdapter を通して値を読む Network（`buildTopology()` の前）を作る。"""
    from tests.fakes.vissim_net import make_network

    network = make_network(replay['layout_name'], control_method=control_method, adapter=ReplayAdapter(replay))
    network.simulation.set('time_step', replay['time_step'])
    return network


class ReplayAdapter(FakeAdapter):
    """`run_until` で記録の次のステップに進み，毎ステップの読み取りにそのステップの値を返す。

    初期化の読み取り（read_attributes など）は FakeAdapter と同じく，渡したコレクション（偽の Net）を読む。
    """

    def __init__(self, replay, network=None):
        super().__init__(network=network)
        self.replay = replay
        self.step_map = {step['time']: step for step in replay['steps']}
        # 時刻 0 の記録（最初の Network.update() で読む値）があれば，run_until の前から読める
        self.current_step = self.step_map.get(0)

    def run_until(self, simulation_time: float) -> None:
        if simulation_time not in self.step_map:
            raise LookupError(f"No recorded step at time {simulation_time}")
        super().run_until(simulation_time)
        self.current_step = self.step_map[simulation_time]

    def stop(self) -> None:
        super().stop()
        self.current_step = self.step_map.get(0)

    def _stepRows(self, key):
        if self.current_step is None:
            raise LookupError('No step has been run yet (call run_until first)')
        return tuple(tuple(row) for row in self.current_step[key])

    def _readStep(self, method_name):
        self.calls.append((method_name,))
        return self._stepRows(STEP_READ_MAP[method_name])

    def read_all_vehicles(self, net) -> tuple:
        return self._readStep('read_all_vehicles')

    def read_queue_lengths(self, queue_counters) -> tuple:
        return self._readStep('read_queue_lengths')

    def read_delays(self, delay_measurements) -> tuple:
        return self._readStep('read_delays')

    def read_detector_counts(self, data_collection_measurements) -> tuple:
        return self._readStep('read_detector_counts')


def advanceTo(network, time):
    """記録の時刻まで進め，Simulation と同じく現在時刻を合わせる（もうその時刻なら何もしない）。

    Vissim で記録したデータは，Simulation.run が最初に 1 秒進めてから読むので時刻 1 から始まる。
    合成データは時刻 0 から始まる。どちらも記録の時刻どおりに進めれば同じループで回せる。
    """
    port = network.vissim.simulator_port
    if port.get_simulation_time() != time:
        port.run_until(time)
    network.simulation.set('current_time', port.get_simulation_time())
