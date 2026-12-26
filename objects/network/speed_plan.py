"""希望速度・右左折の速度・車種の割合を，設定から決める（docs/design/unify-speed-settings.md）。

値の置き場所:
- 希望速度の水準: roads.csv の max_speed（km/h。制御器も同じ値を読む）
- 希望速度の幅: config.yaml の simulation.traffic.desired_speed_offset_kmh（max_speed に足す [下, 上]）
- 右左折の速度: simulation.traffic.turn_lateral_acceleration（m/s²）と，減速区間のあるコネクタの曲がる半径
- 車種の割合: config/meta/vehicles.csv

ここで作る速度の計画（buildSpeedPlan の dict）はシミュレーターによらない。
Vissim は COM で希望速度分布として，SUMO は車線の速度と vType の speedFactor として使う。
速度の区間は [下限, 上限] km/h の一様分布を表す。
"""
import math
from pathlib import Path

import pandas as pd

DEFAULT_TRAFFIC_SETTINGS = {
    'desired_speed_offset_kmh': (-2.0, 8.0),
    'turn_lateral_acceleration': 3.0,
}
SHARE_TOLERANCE = 1e-6


def normalizeTrafficSettings(traffic):
    """simulation.traffic を読み，既定値を補って検査する。"""
    settings = {**DEFAULT_TRAFFIC_SETTINGS, **(traffic or {})}
    unknown = set(settings) - set(DEFAULT_TRAFFIC_SETTINGS)
    if unknown:
        raise ValueError(f'Unknown simulation.traffic keys: {sorted(unknown)}')
    offset = tuple(float(value) for value in settings['desired_speed_offset_kmh'])
    if len(offset) != 2 or offset[0] > offset[1]:
        raise ValueError(f'desired_speed_offset_kmh must be [lower, upper]: {offset}')
    acceleration = float(settings['turn_lateral_acceleration'])
    if acceleration <= 0:
        raise ValueError(f'turn_lateral_acceleration must be positive: {acceleration}')
    return {'desired_speed_offset_kmh': offset, 'turn_lateral_acceleration': acceleration}


def desiredSpeedRange(max_speed, offset):
    """道路の希望速度の区間 [max_speed + 下, max_speed + 上]（km/h）"""
    lower, upper = offset
    if lower > upper:
        raise ValueError(f'offset must be [lower, upper]: {offset}')
    return (float(max_speed + lower), float(max_speed + upper))


def turnRadius(points):
    """点列の曲がる半径（m）。始点・道のりの中ほどの点・終点を通る円の半径。まっすぐなら inf。"""
    if len(points) < 3:
        return math.inf
    lengths = [0.0]
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        lengths.append(lengths[-1] + math.hypot(x2 - x1, y2 - y1))
    half = lengths[-1] / 2
    middle_index = min(range(1, len(points) - 1), key=lambda index: abs(lengths[index] - half))
    (x1, y1), (x2, y2), (x3, y3) = points[0], points[middle_index], points[-1]
    a = math.hypot(x2 - x1, y2 - y1)
    b = math.hypot(x3 - x2, y3 - y2)
    c = math.hypot(x3 - x1, y3 - y1)
    twice_area = abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
    if twice_area <= 1e-9 * max(a * b, 1e-12):
        return math.inf
    return a * b * c / (2 * twice_area)


def turnSpeedLevel(radius, lateral_acceleration, max_speed):
    """右左折の速度の水準 v = √(a·r)（km/h）。max_speed を上限にする。"""
    if lateral_acceleration <= 0:
        raise ValueError(f'lateral_acceleration must be positive: {lateral_acceleration}')
    if math.isinf(radius):
        return float(max_speed)
    return min(math.sqrt(lateral_acceleration * radius) * 3.6, float(max_speed))


def turnSpeedRange(radius, lateral_acceleration, max_speed, offset):
    """右左折の速度の区間（km/h）。

    水準は v = √(a·r) で，max_speed を上限にする。幅は希望速度と同じ比率
    （水準 × (max_speed + 下) / max_speed 〜 水準 × (max_speed + 上) / max_speed）。
    """
    level = turnSpeedLevel(radius, lateral_acceleration, max_speed)
    if level == max_speed:
        return desiredSpeedRange(max_speed, offset)
    lower, upper = desiredSpeedRange(max_speed, offset)
    return (level * lower / max_speed, level * upper / max_speed)


def readVehicleMix(path):
    """config/meta/vehicles.csv: category,vissim_vehicle_type,share（share の合計は 1）"""
    frame = pd.read_csv(Path(path), index_col=False, encoding='utf-8-sig')
    mix = [
        {'category': str(row.category), 'vissim_vehicle_type': int(row.vissim_vehicle_type), 'share': float(row.share)}
        for row in frame.itertuples(index=False)
    ]
    total = sum(row['share'] for row in mix)
    if not mix or abs(total - 1.0) > SHARE_TOLERANCE:
        raise ValueError(f'vehicle shares must sum to 1: {total} ({path})')
    return mix


def _roadOfLinkMap(inpx, road_link_tags_df):
    """リンク番号 -> 道路 ID。コネクタは上流のリンクをたどって道路を決める。"""
    road_of_link = {int(row.link_id): int(row.road_id) for row in road_link_tags_df.itertuples(index=False)}
    from_link = {link['no']: link['from_link'] for link in inpx['links']}

    def roadOf(link_no):
        seen = set()
        while link_no not in road_of_link:
            if link_no is None or link_no in seen:
                raise ValueError(f'link {link_no} does not belong to any road')
            seen.add(link_no)
            link_no = from_link.get(link_no)
        return road_of_link[link_no]

    return roadOf


def buildSpeedPlan(inpx, roads_df, road_link_tags_df, traffic, vehicle_mix):
    """速度の計画を作る。

    返す dict:
    - road_speeds: 道路 ID -> 希望速度の区間
    - entry_speed: 流入時の希望速度の区間（車両構成は全流入で共通なので，流入する道路の max_speed はそろっている必要がある）
    - desired_speed_decisions: 希望速度判断の番号 -> {'speed': その道路の区間, 'vehicle_classes': 車両クラス}
    - reduced_speed_areas: 減速区間の番号 -> {'speed': 右左折の速度の区間, 'vehicle_classes': 車両クラス}
    - connector_speeds: 減速区間のあるコネクタのリンク番号 -> 右左折の速度の区間（SUMO の車線の速度に使う）
    - vehicle_mix: 車種の割合（readVehicleMix の形）
    - speed_factor: 希望速度の区間 ÷ 流入する道路の max_speed（SUMO の speedFactor の一様分布の区間）
    - link_levels: リンク番号 -> 速度の水準（km/h。SUMO の車線の速度）。道路のリンクは max_speed，
      減速区間のあるコネクタは右左折の速度，ほかのコネクタは上流の道路の max_speed
    """
    traffic = normalizeTrafficSettings(traffic)
    offset = traffic['desired_speed_offset_kmh']
    acceleration = traffic['turn_lateral_acceleration']
    max_speeds = {int(row.id): float(row.max_speed) for row in roads_df.itertuples(index=False)}
    road_speeds = {road_id: desiredSpeedRange(max_speed, offset) for road_id, max_speed in max_speeds.items()}
    roadOf = _roadOfLinkMap(inpx, road_link_tags_df)

    input_max_speeds = {max_speeds[roadOf(item['link'])] for item in inpx['vehicle_inputs']}
    if len(input_max_speeds) != 1:
        raise ValueError(f'input roads must share one max_speed (vehicle composition is shared): {sorted(input_max_speeds)}')
    entry_max_speed = input_max_speeds.pop()
    entry_speed = desiredSpeedRange(entry_max_speed, offset)

    desired_speed_decisions = {
        decision['no']: {
            'speed': road_speeds[roadOf(decision['link'])], 'vehicle_classes': list(decision['vehicle_classes']),
        }
        for decision in inpx['desired_speed_decisions']
    }

    links = {link['no']: link for link in inpx['links']}
    reduced_speed_areas = {}
    connector_speeds = {}
    link_levels = {link_no: max_speeds[roadOf(link_no)] for link_no in links}
    for area in inpx['reduced_speed_areas']:
        max_speed = max_speeds[roadOf(area['link'])]
        radius = turnRadius(links[area['link']]['points'])
        link_levels[area['link']] = turnSpeedLevel(radius, acceleration, max_speed)
        speed = turnSpeedRange(radius, acceleration, max_speed, offset)
        reduced_speed_areas[area['no']] = {'speed': speed, 'vehicle_classes': list(area['vehicle_classes'])}
        connector_speeds[area['link']] = speed

    return {
        'road_speeds': road_speeds,
        'entry_speed': entry_speed,
        'desired_speed_decisions': desired_speed_decisions,
        'reduced_speed_areas': reduced_speed_areas,
        'connector_speeds': connector_speeds,
        'vehicle_mix': [dict(row) for row in vehicle_mix],
        'speed_factor': (entry_speed[0] / entry_max_speed, entry_speed[1] / entry_max_speed),
        'link_levels': link_levels,
    }
