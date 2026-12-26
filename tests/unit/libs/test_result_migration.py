"""`libs.result_migration` のテスト。古いレイアウト名の結果を，新しい名前と右左折率の段に移す。"""
import pandas as pd
import pytest

from libs.result_migration import applyMigration, main, planMigration

RENAMES = {
    '9-4-1-c-3-sb': {'layout': '9-4-1-short-branch', 'turn_ratio': 'all_3'},
    '7-4-1': {'layout': '7-4-1', 'turn_ratio': 'per_intersection_1-7'},
    '7-4-1-sb': {'layout': '7-4-1-short-branch', 'turn_ratio': 'per_intersection_1-7'},
}


def write_result(data_dir, *parts):
    """performance_metrics/<parts...>/simulator_<n>/mpc/config_1/intersection_1/performance_metrics.csv"""
    intersection_dir = data_dir.joinpath('performance_metrics', *parts, 'mpc', 'config_1', 'intersection_1')
    intersection_dir.mkdir(parents=True)
    (intersection_dir / 'performance_metrics.csv').write_text('time,queue\n0,1\n', encoding='utf-8')
    (intersection_dir.parents[2] / 'config.yaml').write_text('seed: 1\n', encoding='utf-8')
    return intersection_dir


def write_session(path, layouts):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        'episode': range(1, len(layouts) + 1), 'total_reward': 0.0,
        'layout': layouts, 'inflow': 'balanced_800', 'simulation_time': 500,
    }).to_csv(path, index=False)
    return path


def kinds(actions):
    return sorted(action.kind for action in actions)


@pytest.fixture
def data_dir(tmp_path):
    data_dir = tmp_path / 'data'
    write_result(data_dir, '9-4-1-c-3-sb', 'balanced_800', 'simulator_1')
    write_result(data_dir, '7-4-1', 'main-minor', 'simulator_1')
    write_session(data_dir / 'drl' / 'simulator_1' / 'config_1' / 'session' / 'session.csv', ['7-4-1', '7-4-1-sb'])
    return data_dir


def test_plan_lists_moves_and_session_rewrites_without_changing_files(data_dir):
    actions = planMigration(data_dir, RENAMES)

    assert kinds(actions) == ['move', 'move', 'session']
    moves = {action.source.relative_to(data_dir).as_posix(): action.target.relative_to(data_dir).as_posix()
             for action in actions if action.kind == 'move'}
    assert moves == {
        'performance_metrics/9-4-1-c-3-sb/balanced_800': 'performance_metrics/9-4-1-short-branch/all_3/balanced_800',
        'performance_metrics/7-4-1/main-minor': 'performance_metrics/7-4-1/per_intersection_1-7/main-minor',
    }
    # 予定を作るだけでは何も変わらない
    assert (data_dir / 'performance_metrics' / '9-4-1-c-3-sb').exists()


def test_apply_moves_results_and_rewrites_sessions(data_dir):
    applyMigration(planMigration(data_dir, RENAMES), data_dir / 'result_migration.log')

    new_csv = (data_dir / 'performance_metrics' / '9-4-1-short-branch' / 'all_3' / 'balanced_800' / 'simulator_1'
               / 'mpc' / 'config_1' / 'intersection_1' / 'performance_metrics.csv')
    assert new_csv.read_text(encoding='utf-8') == 'time,queue\n0,1\n'
    assert not (data_dir / 'performance_metrics' / '9-4-1-c-3-sb').exists()   # 空になった古いディレクトリは消す
    assert (data_dir / 'performance_metrics' / '7-4-1' / 'per_intersection_1-7' / 'main-minor' / 'simulator_1').is_dir()
    assert not (data_dir / 'performance_metrics' / '7-4-1' / 'main-minor').exists()

    session = pd.read_csv(data_dir / 'drl' / 'simulator_1' / 'config_1' / 'session' / 'session.csv')
    assert list(session['layout']) == ['7-4-1', '7-4-1-short-branch']
    assert list(session['turn_ratio']) == ['per_intersection_1-7', 'per_intersection_1-7']
    assert list(session.columns).index('turn_ratio') == list(session.columns).index('inflow') + 1

    log = (data_dir / 'result_migration.log').read_text(encoding='utf-8')
    assert '9-4-1-c-3-sb' in log and 'session.csv' in log


def test_second_run_has_nothing_to_do(data_dir):
    applyMigration(planMigration(data_dir, RENAMES), data_dir / 'result_migration.log')

    assert planMigration(data_dir, RENAMES) == []


def test_existing_simulator_dir_is_not_overwritten(data_dir):
    # 移す先に同じ流入がすでにある（新しい形で回した結果がある）: simulator_* ごとに移し，同じ名前があれば移さない
    write_result(data_dir, '9-4-1-short-branch', 'all_3', 'balanced_800', 'simulator_1')
    write_result(data_dir, '9-4-1-c-3-sb', 'balanced_800', 'simulator_2')

    actions = [action for action in planMigration(data_dir, RENAMES) if '9-4-1' in action.source.as_posix()]

    assert kinds(actions) == ['conflict', 'move']
    conflict = next(action for action in actions if action.kind == 'conflict')
    assert conflict.source.name == 'simulator_1'

    applyMigration(actions, data_dir / 'result_migration.log')
    assert (data_dir / 'performance_metrics' / '9-4-1-short-branch' / 'all_3' / 'balanced_800' / 'simulator_2').is_dir()
    assert (data_dir / 'performance_metrics' / '9-4-1-c-3-sb' / 'balanced_800' / 'simulator_1').is_dir()   # 残る


def test_unknown_layout_is_reported(data_dir):
    write_result(data_dir, 'old-name', 'balanced_800', 'simulator_1')
    write_session(data_dir / 'drl' / 'simulator_1' / 'config_2' / 'session' / 'session.csv', ['7-4-1', 'old-name'])

    actions = planMigration(data_dir, RENAMES)

    unknown = [action for action in actions if action.kind == 'unknown']
    assert len(unknown) == 2
    assert all('old-name' in action.detail for action in unknown)


def test_session_with_turn_ratio_is_skipped(data_dir):
    path = data_dir / 'drl' / 'simulator_1' / 'config_1' / 'session' / 'session.csv'
    session = pd.read_csv(path)
    session['turn_ratio'] = 'per_intersection_1-7'
    session.to_csv(path, index=False)

    assert 'session' not in kinds(planMigration(data_dir, RENAMES))


def test_main_shows_plan_and_applies_only_with_flag(data_dir, tmp_path, capsys):
    layout_root = tmp_path / 'layout'
    layout_root.mkdir()
    (layout_root / 'renames.yaml').write_text(
        '9-4-1-c-3-sb: {layout: 9-4-1-short-branch, turn_ratio: all_3}\n', encoding='utf-8',
    )
    session_file = write_session(tmp_path / 'docs' / 'session.csv', ['9-4-1-c-3-sb'])
    argv = ['--data-dir', str(data_dir), '--layout-root', str(layout_root), '--session-file', str(session_file)]

    main(argv)
    assert '9-4-1-short-branch' in capsys.readouterr().out
    assert (data_dir / 'performance_metrics' / '9-4-1-c-3-sb').exists()

    main(argv + ['--apply'])
    assert (data_dir / 'performance_metrics' / '9-4-1-short-branch' / 'all_3' / 'balanced_800').is_dir()
    assert list(pd.read_csv(session_file)['layout']) == ['9-4-1-short-branch']
    assert (data_dir / 'result_migration.log').exists()


def git(repo, *args):
    import subprocess
    return subprocess.run(['git', *args], cwd=repo, check=True, capture_output=True, text=True).stdout


def test_git_option_keeps_tracked_results_tracked(tmp_path):
    # data/performance_metrics は .gitignore にあるが，以前にコミットした結果は git で管理されている。
    # --git では git mv で移し，移した先でも管理を続ける（無視されて消えたように見えないように）
    repo = tmp_path / 'repo'
    data_dir = repo / 'data'
    write_result(data_dir, '9-4-1-c-3-sb', 'balanced_800', 'simulator_1')
    (repo / '.gitignore').write_text('data/performance_metrics\n', encoding='utf-8')
    git(repo, 'init', '-q')
    git(repo, 'add', '.gitignore')
    git(repo, 'add', '-f', 'data')
    git(repo, '-c', 'user.name=t', '-c', 'user.email=t@example.com', 'commit', '-qm', 'init')
    layout_root = tmp_path / 'layout'
    layout_root.mkdir()
    (layout_root / 'renames.yaml').write_text('9-4-1-c-3-sb: {layout: 9-4-1-short-branch, turn_ratio: all_3}\n', encoding='utf-8')

    main(['--data-dir', str(data_dir), '--layout-root', str(layout_root), '--apply', '--git'])

    tracked = git(repo, 'ls-files', 'data').split()
    assert 'data/performance_metrics/9-4-1-short-branch/all_3/balanced_800/simulator_1/config.yaml' in tracked
    assert not any('9-4-1-c-3-sb' in path for path in tracked)
