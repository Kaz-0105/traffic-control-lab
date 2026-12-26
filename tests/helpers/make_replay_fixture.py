"""1-4-1 の合成の再生データ（tests/fixtures/replay/1-4-1-synthetic.json）を作る。

研究室で Vissim から本物のエピソードを記録できるまで，再生テストに使う。乱数は使わない。
リンク・経路・計測器の番号は記録した道路網（tests/fixtures/vissim_net/1-4-1.json）に合わせる。

    uv run python -m tests.helpers.make_replay_fixture

1-4-1 の流入道路（道路 → 本線リンク / 右折分岐リンク / 経路決定）:
    道路 5 → 5 / 11 / 1，道路 4 → 4 / 10 / 2，道路 8 → 8 / 12 / 3，道路 1 → 1 / 9 / 4
経路決定の経路 1・2 は本線から交差点内のコネクタへ，経路 3 は右折分岐を通る。

シナリオ（時刻 0〜4 の 5 ステップ，1 秒ごと。どの信号も赤のままのつもりで，停止線で待つ）:
    道路 5 は待ちが多い（本線に 4 台，右折分岐に 1 台，後ろから 2 台が近づく）。
    道路 1 は待ちが 2 台と近づく 1 台，道路 4 は近づく 1 台，道路 8 は車両なし。
"""
import json
from pathlib import Path

ROOT_DIR_PATH = Path(__file__).resolve().parents[2]
NET_PATH = ROOT_DIR_PATH / 'tests' / 'fixtures' / 'vissim_net' / '1-4-1.json'
OUTPUT_PATH = ROOT_DIR_PATH / 'tests' / 'fixtures' / 'replay' / '1-4-1-synthetic.json'

NUM_STEPS = 5
TIME_STEP = 1
VEHICLE_LENGTH = 4.5
GAP = 2.5  # 待っている車両の間隔（車頭から車頭まで VEHICLE_LENGTH + GAP）
STOP_MARGIN = 1.0  # 先頭の車両が停止線（リンクの終わり）の手前で止まる距離

# 流入道路の本線リンク → (右折分岐リンク, 経路決定)
INPUT_LINK_MAP = {5: (11, 1), 4: (10, 2), 8: (12, 3), 1: (9, 4)}

# 初めの車両: (リンク, 経路, 待っているか, 位置 m, 速度 km/h)。待っている車両の位置は待ち行列から決める
INITIAL_VEHICLES = [
    (5, 2, True, None, 0.0),
    (5, 2, True, None, 0.0),
    (5, 1, True, None, 0.0),
    (5, 2, True, None, 0.0),
    (5, 2, False, 100.0, 40.0),
    (5, 3, False, 60.0, 40.0),
    (11, 3, True, None, 0.0),
    (1, 2, True, None, 0.0),
    (1, 1, True, None, 0.0),
    (1, 2, False, 120.0, 40.0),
    (4, 2, False, 150.0, 40.0),
]


def load_net():
    with open(NET_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)


class Vehicle:
    def __init__(self, vehicle_id, link_id, route, in_queue, position, speed):
        self.id = vehicle_id
        self.link_id = link_id
        self.route = route
        self.in_queue = in_queue
        self.position = position
        self.speed = speed


def routing_decision_of(link_id):
    for main_link_id, (branch_link_id, decision_id) in INPUT_LINK_MAP.items():
        if link_id in (main_link_id, branch_link_id):
            return decision_id
    raise KeyError(link_id)


def next_link_of(vehicle, connectors, routes):
    """車両が次に入るリンク（コネクタ）。本線の経路 3 は右折分岐へのコネクタ，それ以外は経路の行き先。"""
    branch_link_id, decision_id = (INPUT_LINK_MAP[vehicle.link_id] if vehicle.link_id in INPUT_LINK_MAP
                                   else (None, routing_decision_of(vehicle.link_id)))
    if vehicle.route == 3 and branch_link_id is not None:
        return connectors[(vehicle.link_id, branch_link_id)]
    return routes[(decision_id, vehicle.route)]


def place_queues(vehicles, link_length_map):
    """待っている車両を停止線から順に並べる（並べた順が先頭から）。"""
    for link_id in link_length_map:
        queued = [vehicle for vehicle in vehicles if vehicle.link_id == link_id and vehicle.in_queue]
        for index, vehicle in enumerate(queued):
            vehicle.position = link_length_map[link_id] - STOP_MARGIN - index * (VEHICLE_LENGTH + GAP)


def advance(vehicles, link_length_map):
    """走っている車両を進め，待ち行列の最後尾に着いたら止める。"""
    for vehicle in vehicles:
        if vehicle.in_queue:
            continue
        queued_positions = [other.position for other in vehicles
                            if other.link_id == vehicle.link_id and other.in_queue]
        stop_position = (min(queued_positions) - (VEHICLE_LENGTH + GAP) if queued_positions
                         else link_length_map[vehicle.link_id] - STOP_MARGIN)
        position = vehicle.position + vehicle.speed / 3.6 * TIME_STEP
        if position >= stop_position:
            vehicle.position = stop_position
            vehicle.speed = 0.0
            vehicle.in_queue = True
        else:
            vehicle.position = position


def queue_length(vehicles, link_id, link_length):
    positions = [vehicle.position for vehicle in vehicles if vehicle.link_id == link_id and vehicle.in_queue]
    if not positions:
        return 0.0
    return round(link_length - min(positions) + VEHICLE_LENGTH, 1)


def make_steps():
    net = load_net()
    link_length_map = {link['No']: round(link['Length2D'], 1) for link in net['Links']}
    connectors = {(link['FromLink\\No'], link['ToLink\\No']): link['No']
                  for link in net['Links'] if link['FromLink\\No'] is not None}
    routes = {(decision['No'], route['No']): route['DestLink\\No']
              for decision in net['VehicleRoutingDecisionsStatic'] for route in decision['VehRoutSta']}
    travel_time_map = {measurement['No']: (measurement['StartLink\\No'], measurement['EndLink\\No'])
                       for measurement in net['VehicleTravelTimeMeasurements']}
    delay_map = {measurement['No']: travel_time_map[int(measurement['VehTravTmMeas'])]
                 for measurement in net['DelayMeasurements']}
    point_map = {point['No']: point for point in net['DataCollectionPoints']}

    vehicles = [Vehicle(index + 1, link_id, route, in_queue, position, speed)
                for index, (link_id, route, in_queue, position, speed) in enumerate(INITIAL_VEHICLES)]
    place_queues(vehicles, link_length_map)

    steps = []
    for step_index in range(NUM_STEPS):
        # 時刻 0 は初めの状態（最初の Network.update() で読む値）。そのあと 1 ステップずつ進める
        time = step_index * TIME_STEP
        if step_index > 0:
            advance(vehicles, link_length_map)

        vehicle_rows = [
            [vehicle.id, round(vehicle.position, 2), VEHICLE_LENGTH, vehicle.in_queue, vehicle.speed,
             f"{vehicle.link_id}-1", f"{routing_decision_of(vehicle.link_id)}-{vehicle.route}",
             next_link_of(vehicle, connectors, routes)]
            for vehicle in vehicles
        ]
        queue_rows = [[counter['No'], queue_length(vehicles, counter['Link\\No'], link_length_map[counter['Link\\No']])]
                      for counter in net['QueueCounters']]

        # 遅れ: 始点のリンクで待っていて，その計測の終点に向かう車両の数 × 経過時間（最初のステップは値なし）
        delay_rows = []
        for measurement_id, (start_link_id, end_link_id) in delay_map.items():
            num_waiting = sum(1 for vehicle in vehicles
                              if vehicle.link_id == start_link_id and vehicle.in_queue
                              and next_link_of(vehicle, connectors, routes) == end_link_id)
            delay_rows.append([measurement_id, None if step_index == 0 else float(num_waiting * time)])

        # 通過台数: 信号は赤のままなので，交差点の中と流出側は 0。流入側の入口だけ 1 ステップおきに 1 台
        count_rows = []
        for measurement in net['DataCollectionMeasurements']:
            point = point_map[int(measurement['DataCollectionPoints'])]
            link_id = point['Lane\\Link\\No']
            entering = link_id in INPUT_LINK_MAP and point['Pos'] < 1.0 and step_index % 2 == 1
            count_rows.append([measurement['No'], 1 if entering else 0])

        steps.append({
            'time': time,
            'vehicles': vehicle_rows,
            'queue_lengths': queue_rows,
            'delays': delay_rows,
            'detector_counts': count_rows,
        })
    return steps


def main():
    replay = {'layout_name': '1-4-1', 'time_step': TIME_STEP, 'steps': make_steps()}
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(replay, f, ensure_ascii=False, indent=1)
        f.write('\n')


if __name__ == '__main__':
    main()
