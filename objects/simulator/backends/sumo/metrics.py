"""SUMO の車両の動きから，Vissim と同じ定義の計測値を集計する（docs/design/sumo-backend.md 5 章，D7）。

TraCI には依存しない。アダプタは SUMO の内部刻みごとに，車両の位置を Vissim の座標
（リンク・車線・リンク上の位置）に直して update に渡す。

- 評価の窓: Vissim の評価間隔（time_step）と同じく 0 から time_step ごとに区切る。
  時刻 T に読む値は，T までに終わった最後の窓の値（まだ終わった窓がなければ None）。
- 感知器（データ収集点）: 窓の中で位置を通過した台数。1 刻みでコネクタを飛び越えた車両も，
  車両の経路（リンクの並び）から通過を補う。網から出た車両はそのリンクの終端まで進んだものとする。
- 待ち判定: Vissim の待ち行列の設定（開始 5 km/h 未満で待ち，終了 10 km/h 超で解除）を車両ごとに保つ。
- 列長: キューカウンタから上流へ，待ち状態の車両を最大車間（20 m）以内でつないだ長さ（最大 500 m）。
  隣接車線をまとめて見る。窓の中の刻みごとの値の平均。
- 遅れ: 旅行時間計測の始点から終点までの所要時間と，理想の所要時間との差。理想の所要時間は，
  区間ごとの速度の水準（速度の計画の link_levels。SUMO の車線の速度と同じ）× 車両の speedFactor で
  走ったときの時間。右左折のコネクタは右左折の速度なので，右左折の減速は遅れに数えない（Vissim の
  減速区間と同じ）。窓の中に終点を通過した車両の平均（通過した車両がなければ None）。0 で頭打ち。
- 網から出た車両: 経路の終わりまで走ったものとし，最後に見た位置から先の計測点は出た刻みに通ったものとする
  （SUMO で網から出るのは経路の終わりに着いたときだけ。強制移動は切ってある）。
- 境界の扱いは tests/unit/backends/test_sumo_metrics.py と docs/design/sumo-backend.md の M4a で固定している。

暫定の定義（M4 で Vissim と照合する）: 列長は車両の後端まで。Vissim は希望速度が変わったあとの加減速も
理想に入れるが，ここでは区間ごとの速度で近似する。通過時刻は内部刻みの終わりの時刻（補間しない）。
"""
import math
from dataclasses import dataclass, field

from objects.simulator.simulator_port import VEHICLE_COLUMNS

NEW_VEHICLE_POSITION = -1.0


@dataclass
class TrackedVehicle:
    id: int
    plan: object  # demand.PlannedVehicle
    route_index: int = 0
    link: int = None
    lane: int = 1
    position: float = NEW_VEHICLE_POSITION
    speed_kmh: float = 0.0
    length: float = 0.0
    in_queue: bool = False
    travel_starts: dict = field(default_factory=dict)  # 旅行時間計測の番号 -> (始点を通った時刻, 経路の番号, リンク上の位置)


class Window:
    """0 から time_step ごとに区切った評価の窓に値をためる。"""

    def __init__(self, time_step):
        self.time_step = time_step
        self.values = {}  # 窓の番号 -> {key: [値]}

    def index(self, time):
        # 時刻 time の刻みの終わりは (k * dt, (k + 1) * dt] の窓に入る
        return max(math.ceil(round(time / self.time_step, 9)) - 1, 0)

    def add(self, time, key, value):
        self.values.setdefault(self.index(time), {}).setdefault(key, []).append(value)

    def lastCompleted(self, time):
        """時刻 time までに終わった最後の窓の番号（なければ None）"""
        index = math.floor(round(time / self.time_step, 9)) - 1
        return index if index >= 0 else None

    def collect(self, time, keys, reduce, empty):
        index = self.lastCompleted(time)
        if index is None:
            return {key: None for key in keys}
        window = self.values.get(index, {})
        return {key: reduce(window[key]) if key in window else empty for key in keys}

    def prune(self, time):
        last = self.lastCompleted(time)
        if last is None:
            return
        for index in [index for index in self.values if index < last]:
            del self.values[index]


class VissimMetrics:
    def __init__(self, inpx, graph, time_step):
        self.graph = graph
        self.time_step = time_step
        self.link_speeds_ms = None  # リンク -> 速度の水準 m/s（setLinkSpeeds）
        settings = inpx['queue_settings']
        self.queue_begin_kmh = settings['begin_speed_kmh']
        self.queue_end_kmh = settings['end_speed_kmh']
        self.queue_max_clear = settings['max_clear_m']
        self.queue_max_length = settings['max_length_m']
        self.link_lengths = {link['no']: link['length'] for link in inpx['links']}

        # リンク -> そのリンク上の計測点 [(種類, 番号, 位置, 車線)]
        self.points_by_link = {}
        for point in inpx['data_collection_points']:
            self._addPoint(point['link'], ('detector', point['no'], point['pos'], point['lane']))
        for measurement in inpx['travel_time_measurements']:
            self._addPoint(measurement['start_link'], ('travel_start', measurement['no'], measurement['start_pos'], None))
            self._addPoint(measurement['end_link'], ('travel_end', measurement['no'], measurement['end_pos'], None))
        self.detector_measurements = {
            item['no']: item['points'] for item in inpx['data_collection_measurements']
        }
        self.delay_measurements = {
            item['no']: item['travel_time_measurements'] for item in inpx['delay_measurements']
        }
        self.queue_counters = {item['no']: self._upstreamReach(item['link'], item['pos']) for item in inpx['queue_counters']}
        self.reset()

    def setLinkSpeeds(self, link_levels_kmh):
        """遅れの理想の所要時間に使う，リンクごとの速度の水準（km/h。速度の計画の link_levels）"""
        self.link_speeds_ms = {link_no: level / 3.6 for link_no, level in link_levels_kmh.items()}

    def _addPoint(self, link_no, point):
        self.points_by_link.setdefault(link_no, []).append(point)

    def _upstreamReach(self, link_no, position):
        """キューカウンタから上流のリンク -> (距離の定数, 基準の位置)。

        基準の位置より上流（位置が小さい側）の車両の，キューカウンタからの距離 = 定数 + (基準 - 車両の位置)。
        """
        # (上流のリンク, 下流のリンクでのつなぎ目の位置, 上流のリンクでの基準の位置)
        predecessors = {}
        for link in self.graph.links.values():
            if link['from_link'] is None:
                continue
            # 通常のリンク <- コネクタ（コネクタの終端が基準）
            predecessors.setdefault(link['to_link'], []).append((link['no'], link['to_pos'] or 0.0, link['length']))
            # コネクタ <- 通常のリンク（コネクタの始点の位置 from_pos が基準）
            predecessors.setdefault(link['no'], []).append((link['from_link'], 0.0, link['from_pos']))

        reach = {link_no: (0.0, position)}
        frontier = [link_no]
        while frontier:
            current = frontier.pop(0)
            offset, anchor = reach[current]
            for upstream, joint, upstream_anchor in predecessors.get(current, []):
                upstream_offset = offset + (anchor - joint)
                if upstream_offset > self.queue_max_length:
                    continue
                if upstream in reach and reach[upstream][0] <= upstream_offset:
                    continue
                reach[upstream] = (upstream_offset, upstream_anchor)
                frontier.append(upstream)
        return reach

    def reset(self):
        self.vehicles = {}
        self.count_window = Window(self.time_step)
        self.queue_window = Window(self.time_step)
        self.delay_window = Window(self.time_step)
        self.connector_passes = {}  # コネクタ -> 入った台数（エピソードの合計。進路の疎通の確認用）

    # ------------------------------------------------------------------
    # 刻みごとの更新
    # ------------------------------------------------------------------
    def addVehicle(self, plan):
        self.vehicles[plan.id] = TrackedVehicle(plan.id, plan, link=plan.links[0])

    def update(self, time, observations, arrived_ids=()):
        """observations: [(車両番号, リンク, 車線, リンク上の位置 m, 速度 m/s, 車長 m)]"""
        for vehicle_id, link_no, lane, position, speed_ms, length in observations:
            vehicle = self.vehicles.get(vehicle_id)
            if vehicle is None:
                continue
            index = self._routeIndex(vehicle, link_no)
            if index is None:
                continue
            self._passPoints(time, vehicle, index, position, lane)
            for passed in vehicle.plan.links[vehicle.route_index + 1:index + 1]:
                if self.graph.isConnector(passed):
                    self.connector_passes[passed] = self.connector_passes.get(passed, 0) + 1
            vehicle.route_index = index
            vehicle.link = link_no
            vehicle.lane = lane
            vehicle.position = position
            vehicle.speed_kmh = speed_ms * 3.6
            vehicle.length = length
            if vehicle.in_queue:
                vehicle.in_queue = vehicle.speed_kmh <= self.queue_end_kmh
            else:
                vehicle.in_queue = vehicle.speed_kmh < self.queue_begin_kmh

        for vehicle_id in arrived_ids:
            vehicle = self.vehicles.pop(vehicle_id, None)
            if vehicle is None or vehicle.link is None:
                continue
            last_index = len(vehicle.plan.links) - 1
            self._passPoints(time, vehicle, last_index, self.link_lengths[vehicle.plan.links[last_index]], None)

        for counter_no, reach in self.queue_counters.items():
            self.queue_window.add(time, counter_no, self._queueLength(reach))

        for window in (self.count_window, self.queue_window, self.delay_window):
            window.prune(time)

    def _routeIndex(self, vehicle, link_no):
        links = vehicle.plan.links
        for index in range(vehicle.route_index, len(links)):
            if links[index] == link_no:
                return index
        return None

    def _passPoints(self, time, vehicle, index, position, lane=None):
        """前の刻みの位置から (index, position) までに通った計測点を数える"""
        links = vehicle.plan.links
        start_index, start_position = vehicle.route_index, vehicle.position
        for route_index in range(start_index, index + 1):
            for kind, number, point_position, point_lane in self.points_by_link.get(links[route_index], []):
                lower = start_position if route_index == start_index else -math.inf
                upper = position if route_index == index else math.inf
                if not lower < point_position <= upper:
                    continue
                if kind == 'detector':
                    # 車線は，その刻みにいた車線がわかるとき（今のリンク・前のリンク）だけ確かめる
                    known_lane = lane if route_index == index else vehicle.lane if route_index == start_index else None
                    if point_lane is not None and known_lane is not None and known_lane != point_lane:
                        continue
                    self.count_window.add(time, number, 1)
                elif kind == 'travel_start':
                    vehicle.travel_starts[number] = (time, route_index, point_position)
                elif kind == 'travel_end' and number in vehicle.travel_starts:
                    start_time, start_index, start_point = vehicle.travel_starts.pop(number)
                    ideal = self._idealTravelTime(vehicle, start_index, start_point, route_index, point_position)
                    self.delay_window.add(time, number, max((time - start_time) - ideal, 0.0))

    def _idealTravelTime(self, vehicle, start_index, start_position, end_index, end_position):
        """経路の (start_index, start_position) から (end_index, end_position) までを希望速度で走る時間"""
        if self.link_speeds_ms is None:
            raise RuntimeError('Call setLinkSpeeds() before measuring delays.')
        links = vehicle.plan.links
        total = 0.0
        for route_index in range(start_index, end_index + 1):
            link_no = links[route_index]
            lower = start_position if route_index == start_index else 0.0
            upper = end_position if route_index == end_index else self.link_lengths[link_no]
            total += (upper - lower) / (self.link_speeds_ms[link_no] * vehicle.plan.speed_factor)
        return total

    def _queueLength(self, reach):
        queued = []
        for vehicle in self.vehicles.values():
            if not vehicle.in_queue or vehicle.link not in reach:
                continue
            offset, anchor = reach[vehicle.link]
            if vehicle.position > anchor:
                continue
            front = offset + (anchor - vehicle.position)
            queued.append((front, front + vehicle.length))
        queued.sort()
        end = 0.0
        for front, rear in queued:
            if front - end > self.queue_max_clear:
                break
            end = max(end, rear)
        return min(end, self.queue_max_length)

    # ------------------------------------------------------------------
    # 読み出し（Vissim の属性と同じ値）
    # ------------------------------------------------------------------
    def detectorCounts(self, time, measurement_numbers):
        """{データ収集の計測の番号: 台数}（Vehs(Current, Last, All)）"""
        index = self.count_window.lastCompleted(time)
        if index is None:
            return {number: None for number in measurement_numbers}
        window = self.count_window.values.get(index, {})
        return {
            number: sum(len(window.get(point, [])) for point in self.detector_measurements[number])
            for number in measurement_numbers
        }

    def queueLengths(self, time, counter_numbers):
        """{キューカウンタの番号: 平均の列長 m}（QLen(Current, Last)）"""
        return self.queue_window.collect(time, counter_numbers, lambda values: sum(values) / len(values), 0.0)

    def delays(self, time, measurement_numbers):
        """{遅れ計測の番号: 平均の遅れ s}（VehDelay(Current, Last, All)）。通過した車両がなければ None"""
        index = self.delay_window.lastCompleted(time)
        if index is None:
            return {number: None for number in measurement_numbers}
        window = self.delay_window.values.get(index, {})
        result = {}
        for number in measurement_numbers:
            values = [value for travel in self.delay_measurements[number] for value in window.get(travel, [])]
            result[number] = sum(values) / len(values) if values else None
        return result

    def vehicleRows(self):
        """Net.Vehicles と同じ列（VEHICLE_COLUMNS）の行。車両番号の順"""
        rows = []
        for vehicle_id in sorted(self.vehicles):
            vehicle = self.vehicles[vehicle_id]
            if vehicle.position == NEW_VEHICLE_POSITION:
                continue  # まだ網に入っていない
            links = vehicle.plan.links
            index = vehicle.route_index
            route = None
            for choice in vehicle.plan.choices:
                if choice.start_index <= index < choice.end_index:
                    route = f'{choice.decision}-{choice.route}'
                    break
            next_link = links[index + 1] if index + 1 < len(links) else None
            rows.append((
                vehicle.id, vehicle.position, vehicle.length, vehicle.in_queue, vehicle.speed_kmh,
                f'{vehicle.link}-{vehicle.lane}', route, next_link,
            ))
        assert all(len(row) == len(VEHICLE_COLUMNS) for row in rows)
        return rows
