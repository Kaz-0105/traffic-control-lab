"""記録したステップごとの値を返す ReplayAdapter のテスト。"""
import json

import pytest

from tests.fakes.replay import ReplayAdapter, load_replay
from tests.fakes.vissim_com import FakeComCollection

REPLAY = {
    'layout_name': 'test',
    'time_step': 1,
    'steps': [
        {
            'time': 1,
            'vehicles': [[1, 10.0, 4.5, 0, 40.0, '1-1', '1-2', 5]],
            'queue_lengths': [[1, 0.0], [2, 3.5]],
            'delays': [[1, None]],
            'detector_counts': [[1, 0]],
        },
        {
            'time': 2,
            'vehicles': [[1, 21.0, 4.5, 0, 40.0, '1-1', '1-2', 5], [2, 0.5, 4.5, 0, 30.0, '1-1', '1-1', 5]],
            'queue_lengths': [[1, 0.0], [2, 7.0]],
            'delays': [[1, 2.5]],
            'detector_counts': [[1, 1]],
        },
    ],
}


@pytest.fixture
def adapter():
    return ReplayAdapter(REPLAY)


def test_reads_values_of_current_step(adapter):
    adapter.run_until(1)
    assert adapter.read_all_vehicles(None) == ((1, 10.0, 4.5, 0, 40.0, '1-1', '1-2', 5),)
    assert adapter.read_queue_lengths(None) == ((1, 0.0), (2, 3.5))
    assert adapter.read_delays(None) == ((1, None),)
    assert adapter.read_detector_counts(None) == ((1, 0),)


def test_run_until_moves_to_next_step(adapter):
    adapter.run_until(1)
    adapter.run_until(2)
    assert adapter.get_simulation_time() == 2
    assert len(adapter.read_all_vehicles(None)) == 2
    assert adapter.read_queue_lengths(None) == ((1, 0.0), (2, 7.0))


def test_other_reads_go_to_collection(adapter):
    """初期化の読み取り（read_attributes）は，渡したコレクション（偽の Net）を読む。"""
    collection = FakeComCollection([{'No': 1, 'Name': 'a'}])
    assert adapter.read_attributes(collection, ('No', 'Name')) == ((1, 'a'),)


def test_reading_before_first_step_is_error(adapter):
    with pytest.raises(LookupError):
        adapter.read_queue_lengths(None)


def test_run_until_unrecorded_time_is_error(adapter):
    with pytest.raises(LookupError):
        adapter.run_until(5)


def test_step_at_time_zero_is_read_before_run_until():
    replay = {**REPLAY, 'steps': [{**REPLAY['steps'][0], 'time': 0}, REPLAY['steps'][1]]}
    adapter = ReplayAdapter(replay)
    assert adapter.read_queue_lengths(None) == ((1, 0.0), (2, 3.5))
    adapter.run_until(2)
    adapter.stop()
    assert adapter.read_queue_lengths(None) == ((1, 0.0), (2, 3.5))


def test_load_replay(tmp_path):
    path = tmp_path / 'replay.json'
    path.write_text(json.dumps(REPLAY), encoding='utf-8')
    assert load_replay(path) == REPLAY
