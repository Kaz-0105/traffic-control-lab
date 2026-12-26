import numpy as np
import pandas as pd
import pytest

from libs import result_store
from libs.result_store import (
    csvFrames, exportCsv, listIntersections, readCalcTimes, readIntersections, readRoads, writeRun,
)

FOUR_ROAD = pd.DataFrame({'time': [1, 3, 5], 'queue_avg': [0.0, 1.234, 2.5], 'phase': [0, 5, 5], 'reward': [None, -1.0, -2.0]})
THREE_ROAD = pd.DataFrame({'time': [1, 3], 'queue_avg': [4.0, 5.0], 'outflow': [1, 2], 'phase': [1, 1]})
ROAD = pd.DataFrame({'time': [1, 3], 'queue_main': [1.0, 2.0], 'delay_route_4': [np.nan, np.nan], 'speed': [60.0, 57.931]})
ROAD_LEFT = pd.DataFrame({'time': [1, 3], 'queue_main': [3.0, 4.0], 'queue_left': [5.0, 6.0], 'speed': [50.0, 51.0]})
CALC = pd.DataFrame({'time': [1, 3], 'value': [0.126, 0.5]})


def viaCsv(df):
    """今までの保存（小数 2 桁の CSV）を書いて読み直した値。"""
    from io import StringIO
    return pd.read_csv(StringIO(df.to_csv(index=False, float_format='%.2f')))


def writeCsvRun(config_dir):
    """以前の形（交差点・道路ごとの CSV）の結果を作る。"""
    frames = {
        'intersection_1/performance_metrics.csv': FOUR_ROAD,
        'intersection_1/road_1/performance_metrics.csv': ROAD,
        'intersection_1/road_2/performance_metrics.csv': ROAD_LEFT,
        'intersection_1/calc_time.csv': CALC,
        'intersection_10/performance_metrics.csv': THREE_ROAD,
        'intersection_2/performance_metrics.csv': THREE_ROAD,
    }
    for name, df in frames.items():
        path = config_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, float_format='%.2f')
    (config_dir / 'config.yaml').write_text('a: 1\n', encoding='utf-8')
    return config_dir


@pytest.fixture
def config_dir(tmp_path):
    path = tmp_path / 'config_1'
    path.mkdir()
    return path


@pytest.fixture
def written(config_dir):
    writeRun(config_dir, {1: FOUR_ROAD, 10: THREE_ROAD, 2: THREE_ROAD}, {1: {1: ROAD, 2: ROAD_LEFT}}, {1: CALC})
    return config_dir


def test_run_is_stored_in_three_files(written):
    assert sorted(p.name for p in written.iterdir()) == ['calc_time.parquet', 'intersections.parquet', 'roads.parquet']


def test_values_columns_and_types_are_the_same_as_csv(written):
    """列の組が交差点・道路で違っても，全部が欠損の列があっても，CSV を読んだときと同じになる。"""
    intersections = readIntersections(written)
    roads = readRoads(written)

    pd.testing.assert_frame_equal(intersections[1], viaCsv(FOUR_ROAD), check_exact=True)
    pd.testing.assert_frame_equal(intersections[2], viaCsv(THREE_ROAD), check_exact=True)
    pd.testing.assert_frame_equal(roads[1][1], viaCsv(ROAD), check_exact=True)
    pd.testing.assert_frame_equal(roads[1][2], viaCsv(ROAD_LEFT), check_exact=True)
    pd.testing.assert_frame_equal(readCalcTimes(written)[1], viaCsv(CALC), check_exact=True)


def test_intersections_are_in_numeric_order(written, tmp_path):
    assert listIntersections(written) == [1, 2, 10]
    assert list(readIntersections(written)) == [1, 2, 10]
    assert listIntersections(writeCsvRun(tmp_path / 'csv' / 'config_1')) == [1, 2, 10]


def test_rounding_is_the_same_as_csv(config_dir):
    values = np.random.default_rng(0).uniform(-100, 100, 2000).tolist() + [0.125, 0.375, 1.005, 2.675, -0.001]
    df = pd.DataFrame({'time': range(len(values)), 'delay_max': values})

    writeRun(config_dir, {1: df})

    pd.testing.assert_frame_equal(readIntersections(config_dir)[1], viaCsv(df), check_exact=True)


def test_plain_pandas_can_read_the_file(written):
    df = pd.read_parquet(written / 'roads.parquet')

    assert list(df.columns[:3]) == ['intersection', 'road', 'time']
    assert df.groupby(['intersection', 'road']).size().to_dict() == {(1, 1): 2, (1, 2): 2}


def test_csv_results_can_be_read_with_the_same_functions(config_dir):
    writeCsvRun(config_dir)

    pd.testing.assert_frame_equal(readIntersections(config_dir)[1], viaCsv(FOUR_ROAD))
    assert list(readRoads(config_dir)) == [1]
    assert list(readRoads(config_dir)[1]) == [1, 2]
    assert list(readCalcTimes(config_dir)) == [1]


@pytest.mark.parametrize('as_csv', [True, False])
def test_can_read_only_some_intersections(config_dir, as_csv):
    if as_csv:
        writeCsvRun(config_dir)
    else:
        writeRun(config_dir, {1: FOUR_ROAD, 2: THREE_ROAD}, {1: {1: ROAD}}, {1: CALC})

    assert list(readIntersections(config_dir, [2])) == [2]
    assert readRoads(config_dir, [2]) == {}
    assert readCalcTimes(config_dir, [2]) == {}


def test_parquet_is_used_when_both_exist(config_dir):
    writeCsvRun(config_dir)
    writeRun(config_dir, {1: THREE_ROAD})

    assert list(readIntersections(config_dir)) == [1]
    assert readIntersections(config_dir)[1]['queue_avg'].tolist() == [4.0, 5.0]


def test_rerun_overwrites_and_failed_write_keeps_the_old_file(written, monkeypatch):
    writeRun(written, {1: THREE_ROAD})
    assert list(readIntersections(written)) == [1]

    def fail(source, target):
        raise OSError('disk full')
    monkeypatch.setattr(result_store.os, 'replace', fail)
    with pytest.raises(OSError):
        writeRun(written, {1: FOUR_ROAD})
    assert readIntersections(written)[1]['queue_avg'].tolist() == [4.0, 5.0]
    assert not list(written.glob('*.tmp*'))


def test_missing_results_give_empty(config_dir):
    assert listIntersections(config_dir) == []
    assert readIntersections(config_dir) == {} == readRoads(config_dir) == readCalcTimes(config_dir)


def test_csvFrames_uses_the_old_file_names(written, tmp_path):
    names = list(csvFrames(written))

    assert names == list(csvFrames(writeCsvRun(tmp_path / 'csv' / 'config_1')))
    assert 'intersection_1/road_2/performance_metrics.csv' in names and 'intersection_1/calc_time.csv' in names


def test_exportCsv_writes_the_old_files(written, tmp_path):
    exportCsv(written, tmp_path / 'out')

    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / 'out/intersection_1/performance_metrics.csv'), viaCsv(FOUR_ROAD))
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / 'out/intersection_1/road_1/performance_metrics.csv'), viaCsv(ROAD))
