"""Network の結果の保存（_saveMetrics）。記録の DataFrame だけを持たせて確かめる。"""
import pandas as pd
import pytest

from libs.result_store import readCalcTimes, readIntersections, readRoads
from objects.network.network import Network
from tests.fakes.stubs import StubObject

TIME = [1, 3]
ALL_FLAGS = ['queue', 'delay', 'speed', 'outflow', 'phase', 'reward', 'calc_time']


def frame(**columns):
    return pd.DataFrame({'time': TIME, **columns})


def makeNetwork(tmp_path, control_method='drl', flags=ALL_FLAGS, road_scale=True):
    network = Network.__new__(Network)
    network.control_method = control_method
    network.save_flg_map = {name: name in flags for name in ALL_FLAGS}
    network.road_scale_flg = road_scale
    network.save_dir_path = tmp_path
    roads = {1: StubObject(id=11), 2: StubObject(id=12)}
    intersection = StubObject(id=1)
    intersection.input_roads = roads
    network.intersections = StubObject(getAll=lambda *args, **kwargs: [intersection])

    network.queue_records_map = {
        'intersections': {1: frame(avg=[1.0, 2.0], max=[3.0, 4.0])},
        'roads': {11: frame(main=[1.0, 1.0], right=[2.0, 2.0], avg=[1.5, 1.5], max=[2.0, 2.0]),
                  12: frame(main=[1.0, 1.0], left=[7.0, 7.0], avg=[1.5, 1.5], max=[2.0, 2.0])},
    }
    network.delay_records_map = {
        'intersections': {1: frame(avg_1=[1.0, 2.0], avg_2=[1.0, 2.0], max=[3.0, 4.0])},
        'roads': {i: frame(route_1=[1.0, 2.0], avg_1=[1.0, 2.0], avg_2=[1.0, 2.0], max=[3.0, 4.0]) for i in (11, 12)},
    }
    network.speed_records_map = {'intersections': {1: frame(avg=[40.0, 41.126])}, 'roads': {i: frame(avg=[50.0, 51.0]) for i in (11, 12)}}
    network.outflow_records_map = {'intersections': {1: frame(num_vehs=[1, 2])}, 'roads': {i: frame(num_vehs=[0, 1]) for i in (11, 12)}}
    network.phase_records_map = {1: frame(value=[1, 2])}
    network.reward_records_map = {1: pd.DataFrame({'time': [3], 'value': [-1.5]})}
    network.calc_time_records_map = {1: frame(value=[0.1, 0.2])}
    return network


def test_saves_all_metrics(tmp_path):
    makeNetwork(tmp_path)._saveMetrics()

    df = readIntersections(tmp_path)[1]
    assert list(df.columns) == [
        'time', 'queue_avg', 'queue_max', 'delay_avg_1', 'delay_avg_2', 'delay_max', 'speed_avg', 'outflow', 'phase', 'reward',
    ]
    assert df['speed_avg'].tolist() == [40.0, 41.13]
    assert pd.isna(df['reward'][0]) and df['reward'][1] == -1.5
    roads = readRoads(tmp_path)[1]
    assert list(roads[1].columns) == [
        'time', 'queue_main', 'queue_right', 'queue_avg', 'queue_max', 'delay_route_1', 'delay_avg_1', 'delay_avg_2', 'delay_max',
        'speed', 'outflow',
    ]
    assert 'queue_left' in roads[2] and 'queue_right' not in roads[2]
    assert readCalcTimes(tmp_path)[1]['value'].tolist() == [0.1, 0.2]


@pytest.mark.parametrize('kwargs, files', [
    ({'road_scale': False}, ['calc_time.parquet', 'intersections.parquet']),
    ({'control_method': 'scoot'}, ['intersections.parquet', 'roads.parquet']),   # SCOOT は計算時間を記録しない
    ({'flags': ['queue']}, ['intersections.parquet', 'roads.parquet']),
    ({'flags': ['calc_time']}, ['calc_time.parquet']),
    ({'flags': []}, []),
])
def test_files_follow_the_settings(tmp_path, kwargs, files):
    makeNetwork(tmp_path, **kwargs)._saveMetrics()

    assert sorted(path.name for path in tmp_path.iterdir()) == files


def test_reward_is_saved_only_for_drl(tmp_path):
    makeNetwork(tmp_path, control_method='mpc')._saveMetrics()

    assert 'reward' not in readIntersections(tmp_path)[1]
