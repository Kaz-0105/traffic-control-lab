"""Max-Pressure の「動ける車だけを数える」計算のテスト（docs/design/max-pressure-movable-vehicles.md）。

道路は本線 200 m，分岐点 150 m，連結路 6 m（本線と重なる），右折車線 50 m。車長 4.5 m，車間 2.5 m なので 1 台 7 m。
車は先頭（停止線側）から書く。L: 左折，S: 直進，R: 右折，?: 進路が決まっていない。
"""
import pytest

from objects.controllers.max_pressure.max_pressure import Vehicle, count_movable_vehicles, has_entry_space

LEFT, STRAIGHT, RIGHT = 1, 2, 3
ROUTE_IDS = {'L': LEFT, 'S': STRAIGHT, 'R': RIGHT, '?': 0}
MAIN_LENGTH, BRANCH_POSITION, RIGHT_LANE_LENGTH = 200.0, 150.0, 50.0
CONNECTOR_LENGTH = 6.0
LENGTH, GAP = 4.5, 2.5


def queue(routes, front=MAIN_LENGTH, counted=True):
    """front から 7 m おきに止まっている車の列。"""
    return [Vehicle(ROUTE_IDS[route], front - 7.0 * index, LENGTH, counted) for index, route in enumerate(routes)]


def count(main, green, branch='', branch_position=BRANCH_POSITION, turn_ratios=None, lanes=None):
    counts = count_movable_vehicles(
        lanes if lanes is not None else [queue(main) if isinstance(main, str) else main],
        queue(branch, front=45.0), {ROUTE_IDS[route] for route in green},
        turn_ratios=turn_ratios or {LEFT: 1, STRAIGHT: 1, RIGHT: 1},
        main_length=MAIN_LENGTH, branch_position=branch_position,
        connector_length=CONNECTOR_LENGTH if branch_position is not None else 0.0,
        right_lane_length=RIGHT_LANE_LENGTH if branch_position is not None else 0.0, vehicle_gap=GAP,
    )
    return tuple(counts[route_id] for route_id in (LEFT, STRAIGHT, RIGHT))


# --- A. 進めない左折・直進の車が後ろを塞ぐ ---

def test_all_vehicles_move_when_every_route_is_movable():
    assert count('SLRS', 'LSR', branch='RR') == (1, 2, 3)


def test_red_straight_at_head_blocks_left_behind():
    assert count('SLLL', 'L') == (0, 0, 0)


def test_counts_left_until_first_red_straight():
    assert count('LLSL', 'L') == (2, 0, 0)


def test_right_passes_behind_short_blocked_queue():
    # 止まった列は 2 台で 14 m。分岐点は停止線から 50 m なので，後ろの右折車は右折車線に入れる
    assert count('SSR', 'R') == (0, 0, 1)


def test_right_is_blocked_when_queue_reaches_branch():
    # 7 台で 49 m（届かない），8 台で 56 m（届く）
    assert count('S' * 7 + 'R', 'R') == (0, 0, 1)
    assert count('S' * 8 + 'R', 'R') == (0, 0, 0)


def test_blocked_queue_does_not_affect_right_lane():
    assert count('S' * 8, 'R', branch='RRR') == (0, 0, 3)


# --- B. 右折車線があふれて本線を塞ぐ ---

def test_overflowing_right_lane_blocks_vehicles_behind_branch():
    # 8 台（56 m）は右折車線 50 m に収まらず，最後の 1 台が連結路で本線を塞いでいる。
    # 先頭の車は連結路の車の手前（分岐点を少し過ぎた所）で止まる（SUMO で実際に固まった並び）
    behind_branch = queue('SSS', front=151.0)
    assert count(behind_branch, 'LS', branch='R' * 8) == (0, 0, 0)
    assert count(behind_branch, 'LS', branch='R' * 7) == (0, 3, 0)


def test_overflowing_right_lane_does_not_block_vehicles_past_branch():
    vehicles = queue('SS') + queue('SS', front=145.0)
    assert count(vehicles, 'LS', branch='R' * 8) == (0, 2, 0)


def test_right_vehicle_on_main_blocks_when_right_lane_is_full():
    # 7 台で 49 m。次の 1 台は入れないので，その右折車が後ろを塞ぐ
    assert count('SRS', 'LS', branch='R' * 7) == (0, 1, 0)
    assert count('SRS', 'LS', branch='R' * 6) == (0, 2, 0)


def test_right_vehicles_fill_the_lane_one_by_one():
    # 空きは 1 台分。1 台目の右折車は入り，2 台目が塞ぐ
    assert count('RSRS', 'LS', branch='R' * 6) == (0, 1, 0)


def test_full_right_lane_does_not_block_when_right_is_movable():
    assert count(queue('RS', front=145.0), 'SR', branch='R' * 8) == (0, 1, 9)


# --- 道路の形・進路の決まっていない車・数えない車 ---

def test_red_right_blocks_when_road_has_no_right_lane():
    assert count('SRS', 'LS', branch_position=None) == (0, 1, 0)


def test_lanes_are_blocked_independently():
    # type 2: 左車線は左折・直進，右車線は直進・右折。左車線だけが塞がれる
    lanes = [queue('SL'), queue('RR')]
    assert count(None, 'LR', lanes=lanes) == (0, 0, 2)


def test_undecided_vehicle_is_split_by_turn_ratios_and_does_not_block():
    assert count('?L', 'L', turn_ratios={LEFT: 1, STRAIGHT: 2, RIGHT: 1}) == pytest.approx((1.25, 0, 0))


def test_undecided_vehicle_behind_blocked_queue_counts_only_right():
    assert count('S?', 'LR', turn_ratios={LEFT: 1, STRAIGHT: 2, RIGHT: 1}) == pytest.approx((0, 0, 0.25))


def test_vehicle_not_counted_still_blocks():
    vehicles = [Vehicle(STRAIGHT, 200.0, LENGTH, False), Vehicle(LEFT, 193.0, LENGTH, True)]
    assert count(vehicles, 'L') == (0, 0, 0)
    assert count(vehicles, 'LS') == (1, 0, 0)


def test_empty_road_and_no_movable_route():
    assert count('', 'LSR') == (0, 0, 0)
    assert count('LSR', '', branch='R') == (0, 0, 0)


# --- C. 流出道路の入口の空き ---

def stopped(position, in_queue=True):
    return (position, LENGTH, in_queue)


@pytest.mark.parametrize('lanes, expected', [
    ([[]], True),
    ([[stopped(11.4)]], False),                  # 後端が 6.9 m。1 台分（7 m）に足りない
    ([[stopped(11.5)]], True),                   # 後端が 7.0 m
    ([[stopped(5.0, in_queue=False)]], True),    # 動いている車は塞がない
    ([[stopped(100.0), stopped(6.0)]], False),
    ([[stopped(6.0)], []], True),                # どれかの車線に空きがあればよい
])
def test_has_entry_space(lanes, expected):
    assert has_entry_space(lanes, GAP) is expected
