"""結果の変換（convert）・CSV の削除（clean）・書き出し（export）のコマンド。"""
import pandas as pd
import pytest

from libs import result_store
from libs.result_store import csvFrames, main, readIntersections
from tests.unit.libs.test_result_store import writeCsvRun


@pytest.fixture
def root(tmp_path):
    """CSV の結果 2 回分と，対象でないディレクトリ。"""
    root = tmp_path / 'data'
    for method in ('mpc', 'scoot'):
        writeCsvRun(root / 'performance_metrics' / '7-4-1' / 'all' / 'x' / 'simulator_1' / method / 'config_1')
    (root / 'drl' / 'simulator_1' / 'config_1' / 'session').mkdir(parents=True)
    (root / 'drl' / 'simulator_1' / 'config_1' / 'session' / 'session.csv').write_text('episode\n1\n', encoding='utf-8')
    return root


def run(*args):
    return main([*map(str, args), '--jobs', '1'])


def listFiles(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file())


def mpcDir(root):
    return root / 'performance_metrics/7-4-1/all/x/simulator_1/mpc/config_1'


def test_convert_adds_parquet_and_keeps_csv(root):
    before = listFiles(root)
    expected = {name: pd.read_csv(mpcDir(root) / name) for name in csvFrames(mpcDir(root))}

    assert run('convert', root) == 0

    added = set(listFiles(root)) - set(before)
    assert len(added) == 2 * 3 and all(name.endswith('.parquet') for name in added)
    assert set(before) <= set(listFiles(root))
    for name, df in csvFrames(mpcDir(root)).items():
        pd.testing.assert_frame_equal(df, expected[name], check_exact=True)


def test_convert_keeps_more_than_two_decimals(root):
    path = mpcDir(root) / 'intersection_2/performance_metrics.csv'
    path.write_text('time,queue_avg\n1,0.123456789\n', encoding='utf-8')

    run('convert', root)

    assert readIntersections(mpcDir(root))[2]['queue_avg'].tolist() == [0.123456789]


def test_convert_does_not_overwrite_existing_parquet(root):
    """Parquet は，CSV より新しい実行の結果かもしれない。"""
    result_store.writeRun(mpcDir(root), {1: pd.DataFrame({'time': [1], 'queue_avg': [9.0]})})

    run('convert', root)

    assert readIntersections(mpcDir(root))[1]['queue_avg'].tolist() == [9.0]


@pytest.mark.parametrize('command', ['convert', 'clean'])
def test_dry_run_changes_nothing(root, command):
    if command == 'clean':
        run('convert', root)
    before = listFiles(root)

    assert run(command, root, '--dry-run') == 0

    assert listFiles(root) == before


def test_convert_removes_parquet_that_does_not_match(root, monkeypatch):
    original = result_store._readParquet
    monkeypatch.setattr(result_store, '_readParquet', lambda *args: {k: df + 1 for k, df in original(*args).items()})

    assert run('convert', root) == 1

    assert not list(root.rglob('*.parquet'))


def test_convert_reports_broken_csv_and_continues(root):
    (mpcDir(root) / 'intersection_2/performance_metrics.csv').write_text('', encoding='utf-8')

    assert run('convert', root) == 1

    assert not (mpcDir(root) / 'intersections.parquet').exists()
    assert len(list(root.rglob('intersections.parquet'))) == 1   # もう 1 回分は変換される


def test_clean_deletes_only_converted_csv(root):
    run('convert', root)

    assert run('clean', root) == 0

    assert sorted(p.name for p in mpcDir(root).iterdir()) == ['calc_time.parquet', 'config.yaml', 'intersections.parquet', 'roads.parquet']
    assert (root / 'drl/simulator_1/config_1/session/session.csv').exists()


def test_clean_keeps_csv_without_parquet(root):
    before = listFiles(root)

    assert run('clean', root) == 1

    assert listFiles(root) == before


@pytest.mark.parametrize('change', ['value', 'missing'])
def test_clean_keeps_the_whole_run_when_something_differs(root, change):
    run('convert', root)
    path = mpcDir(root) / 'intersection_2/performance_metrics.csv'
    if change == 'value':
        path.write_text(path.read_text(encoding='utf-8').replace('4.00', '4.01'), encoding='utf-8')
    else:
        path.unlink()
    before = [name for name in listFiles(root) if '/mpc/' in name]

    assert run('clean', root) == 1

    assert [name for name in listFiles(root) if '/mpc/' in name] == before
    assert not [name for name in listFiles(root) if '/scoot/' in name and name.endswith('.csv')]


def test_clean_keeps_unknown_files(root):
    run('convert', root)
    note = mpcDir(root) / 'intersection_1/note.txt'
    note.write_text('memo', encoding='utf-8')

    run('clean', root)

    assert note.exists()


def test_export_writes_csv_tree_with_config(root, tmp_path):
    before = {name: pd.read_csv(root / name) for name in listFiles(root) if '/mpc/' in name and name.endswith('.csv')}
    run('convert', root)
    run('clean', root)

    assert run('export', root, tmp_path / 'out') == 0

    for name, df in before.items():
        pd.testing.assert_frame_equal(pd.read_csv(tmp_path / 'out' / name), df)
    assert (mpcDir(tmp_path / 'out') / 'config.yaml').exists()
