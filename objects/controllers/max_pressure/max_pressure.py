"""Max-Pressure 制御の計算（MaxPressureController・Vissim に依存しない関数）。

Varaiya (2013) の Max-Pressure:
    移動 (i, j) の圧力   w_ij = x_ij - sum_k r_jk * x_jk
    フェーズ p の圧力    P_p  = sum_{(i, j) in p} w_ij
    各判断時点で P_p が最大のフェーズを選ぶ。

x は進路ごとの車両数，r は流出先の道路の右左折率。飽和交通流率はすべての移動で等しいとみなす。

改良版（pressure_type: movable）は，x_ij をフェーズごとに「青にしたら動ける車」だけで数える
（count_movable_vehicles）。左折と直進が同じ車線を使う道路では，赤の進路の車が青の進路の車を塞ぐため
（docs/investigations/max-pressure-gridlock.md）。
MaxPressureController は道路から車両データを集めてここに渡すだけにする。
テストは tests/unit/controllers/test_max_pressure.py。
"""
from collections.abc import Collection, Iterable, Sequence
from typing import NamedTuple


def count_route_vehicles(route_ids: Iterable[int], turn_ratios: dict[int, float]) -> dict[int, float]:
    """道路上の車両を進路（route_id）ごとに数える。

    route_id が 0（まだ経路決定点を通っていない）の車両は，右左折率で各進路に按分する。
    """
    route_counts = {route_id: 0.0 for route_id in turn_ratios}
    num_undecided = 0
    for route_id in route_ids:
        route_id = int(route_id)
        if route_id == 0:
            num_undecided += 1
        else:
            route_counts[route_id] += 1.0

    if num_undecided > 0:
        total_ratio = sum(turn_ratios.values())
        for route_id, ratio in turn_ratios.items():
            route_counts[route_id] += num_undecided * ratio / total_ratio
    return route_counts


def downstream_load(route_counts: dict[int, float], turn_ratios: dict[int, float]) -> float:
    """流出先の道路の混み具合 sum_k r_jk * x_jk（r は右左折率を合計 1 に正規化したもの）。"""
    total_ratio = sum(turn_ratios.values())
    return sum(ratio / total_ratio * route_counts[route_id] for route_id, ratio in turn_ratios.items())


def movement_of_signal_group(signal_group_id: int, num_roads: int) -> tuple[int, int]:
    """信号グループ ID を（流入道路の order, 進路 ID）に直す。"""
    road_order_id = (signal_group_id - 1) // (num_roads - 1) + 1
    route_id = (signal_group_id - 1) % (num_roads - 1) + 1
    return road_order_id, route_id


def output_road_order(input_order_id: int, route_id: int, num_roads: int) -> int:
    """流入道路の order と進路 ID から，流出道路の order を求める。

    VehicleRoutes の定義 route_id = (流出側 order - 流入側 order) % 道路数 の逆。
    """
    return (input_order_id - 1 + route_id) % num_roads + 1


def phase_pressures(phase_map: dict[int, list[int]], movement_pressure_map: dict[tuple[int, int], float],
                    num_roads: int) -> dict[int, float]:
    """フェーズごとに，青になる移動の圧力を足す。phase_map は {phase_id: [signal_group_id, ...]}。"""
    pressures = {}
    for phase_id, signal_group_ids in phase_map.items():
        movements = {movement_of_signal_group(signal_group_id, num_roads) for signal_group_id in signal_group_ids}
        pressures[phase_id] = sum(movement_pressure_map[movement] for movement in sorted(movements))
    return pressures


def select_phase(phase_pressure_map: dict[int, float], current_phase_id: int) -> int:
    """圧力が最大のフェーズを選ぶ。同点なら今のフェーズを続け，それ以外は ID が小さいものを選ぶ。"""
    max_pressure = max(phase_pressure_map.values())
    candidates = [phase_id for phase_id, pressure in phase_pressure_map.items() if pressure == max_pressure]
    if current_phase_id in candidates:
        return current_phase_id
    return min(candidates)


class Vehicle(NamedTuple):
    """流入道路の車 1 台。position は車の前端の位置（リンクの始点から），counted が False の車は塞ぐだけで数えない。"""
    route_id: int
    position: float
    length: float
    counted: bool = True


def count_movable_vehicles(main_lanes: Iterable[Sequence[Vehicle]], branch_vehicles: Iterable[Vehicle],
                           movable_routes: Collection[int], turn_ratios: dict[int, float], main_length: float,
                           branch_position: float | None, connector_length: float,
                           right_lane_length: float, vehicle_gap: float) -> dict[int, float]:
    """流入道路の車のうち，movable_routes の進路だけが進めるときに動ける車を，進路ごとに数える。

    main_lanes: 本線の車線ごとの車。先頭（停止線側）から並べる
    branch_vehicles: 本線から分かれた車（右折車線とそこへの連結路の車）
    branch_position: 本線の上の分岐点の位置。右折車線がなければ None
    connector_length: 本線から右折車線への連結路の長さ。本線と重なっているので，ここに止まった車は本線を塞ぐ
    right_lane_length: 右折車線の長さ（連結路は含まない）

    本線は車線ごとに先頭から見る:
    - 進めない左折・直進の車は止まり，後ろの左折・直進の車を塞ぐ。右折車は，止まった列が分岐点に届くまでは右折車線に入れる。
    - 進めない右折車は右折車線に空きがあれば入り，なければ後ろを塞ぐ。右折車線からあふれて連結路に止まった車は本線を塞ぐ。
    - 進路が決まっていない車（route_id 0）は右左折率で按分し，後ろを塞がないとみなす。
    """
    right_route_id = max(turn_ratios)
    has_branch = branch_position is not None
    total_ratio = sum(turn_ratios.values())
    counts = {route_id: 0.0 for route_id in turn_ratios}

    def add(vehicle, route_ids):
        if not vehicle.counted:
            return
        if vehicle.route_id != 0:
            counts[vehicle.route_id] += 1.0
            return
        for route_id in route_ids:
            counts[route_id] += turn_ratios[route_id] / total_ratio

    right_lane_space = right_lane_length
    for vehicle in branch_vehicles:
        right_lane_space -= vehicle.length + vehicle_gap
        if vehicle.route_id in movable_routes:
            add(vehicle, ())

    right_movable = right_route_id in movable_routes
    for vehicles in main_lanes:
        stopped_length = 0.0  # 停止線から続く，進めない車の列の長さ
        for vehicle in vehicles:
            if has_branch and not right_movable and right_lane_space < 0 and vehicle.position < branch_position + connector_length:
                break  # 右折車線からあふれて連結路に止まった車が，本線を塞いでいる

            queue_reaches_branch = not has_branch or main_length - stopped_length < branch_position
            if stopped_length > 0 and queue_reaches_branch:
                break

            occupied_length = vehicle.length + vehicle_gap
            if vehicle.route_id == 0:
                passable = movable_routes if stopped_length == 0 else {right_route_id} & set(movable_routes)
                add(vehicle, passable)
            elif vehicle.route_id == right_route_id and has_branch:
                if right_movable:
                    add(vehicle, ())
                elif right_lane_space >= occupied_length:
                    right_lane_space -= occupied_length
                else:
                    break
            elif stopped_length == 0 and vehicle.route_id in movable_routes:
                add(vehicle, ())
            else:
                stopped_length += occupied_length
    return counts


def has_entry_space(lanes: Iterable[Sequence[tuple[float, float, bool]]], vehicle_gap: float) -> bool:
    """道路の入口に 1 台分の空きがあるか。lanes は車線ごとの車の (position, length, in_queue)。

    待ち行列に入っている最後尾の車の後端が，道路の始点から 1 台分（その車の車長 + 車間）に足りない車線は空きがない。
    どれかの車線に空きがあればよい。
    """
    def lane_has_space(vehicles):
        if len(vehicles) == 0:
            return True
        position, length, in_queue = min(vehicles)
        return not in_queue or position - length >= length + vehicle_gap

    return any(lane_has_space(vehicles) for vehicles in lanes)
