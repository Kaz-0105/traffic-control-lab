"""研究室で使う記録（tests/helpers/record_vissim_steps.py）のテスト。

Vissim の代わりに合成の再生データを流し，記録したものが元の再生データに戻ることを確かめる。
"""
import json

from tests.fakes.replay import ReplayAdapter, advanceTo, load_replay, load_replay_fixture
from tests.fakes.vissim_net import make_network
from tests.helpers.record_vissim_steps import StepRecorder, makeRecordingAdapterClass, writeReplay


def record_synthetic_replay():
    replay = load_replay_fixture('1-4-1-synthetic')
    recorder = StepRecorder(layout_name=replay['layout_name'], time_step=replay['time_step'])
    adapter = makeRecordingAdapterClass(ReplayAdapter, recorder)(replay)
    network = make_network(replay['layout_name'], control_method='max_pressure', adapter=adapter)
    network.buildTopology()

    for step in replay['steps']:
        advanceTo(network, step['time'])
        network.update()
    return replay, recorder, adapter


def test_recorded_steps_round_trip_to_replay():
    replay, recorder, _ = record_synthetic_replay()
    assert json.loads(json.dumps(recorder.toReplay())) == replay


def test_initialization_reads_are_not_recorded():
    _, recorder, _ = record_synthetic_replay()
    assert all(set(step) == {'time', 'vehicles', 'queue_lengths', 'delays', 'detector_counts'}
               for step in recorder.toReplay()['steps'])


def test_recording_stops_after_first_episode():
    """Vissim は stop() のあと次のエピソードに進むので，最初のエピソードだけを記録する。"""
    replay, recorder, adapter = record_synthetic_replay()
    adapter.stop()
    adapter.run_until(replay['steps'][1]['time'])
    adapter.read_queue_lengths(None)
    assert json.loads(json.dumps(recorder.toReplay())) == replay


def test_written_replay_can_be_loaded(tmp_path):
    replay, recorder, _ = record_synthetic_replay()
    path = tmp_path / 'recorded.json'
    writeReplay(recorder.toReplay(), path)
    assert load_replay(path) == replay
