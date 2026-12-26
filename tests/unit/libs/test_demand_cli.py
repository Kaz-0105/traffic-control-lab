"""`uv run python -m libs.demand list / show / check`（需要のパターンを探す・見る・検査する）。"""
import shutil
from pathlib import Path

import pytest

from libs.demand import main

ROOT_DIR_PATH = Path(__file__).resolve().parents[3]
LAYOUT_ROOT = ROOT_DIR_PATH / 'layout'


def run(capsys, *args):
    code = main([*args, '--layout-root', str(LAYOUT_ROOT)])
    return code, capsys.readouterr().out


def test_list_shows_every_layout_and_pattern(capsys):
    code, out = run(capsys, 'list')
    assert code == 0
    for name in ('1-4-1', '7-4-1', '7-4-1-short-branch', '7-4-3', '9-4-1', '9-4-1-short-branch'):
        assert f'isolated/{name}' in out or f'connected/{name}' in out
    for pattern_id in ('main-minor', 'balanced_800', 'per_intersection_1-7', 'all_3'):
        assert pattern_id in out
    assert 'legacy' not in out
    # パターンの description も出す
    assert '主道路と従道路' in out


def test_list_one_layout(capsys):
    code, out = run(capsys, 'list', '--layout', '7-4-1')
    assert code == 0
    assert 'isolated/7-4-1' in out
    assert '7-4-1-short-branch' not in out
    assert '9-4-1' not in out


def test_list_summarizes_inflows_and_turn_ratios(capsys):
    _, out = run(capsys, 'list', '--layout', '7-4-1')
    lines = {line.split()[0]: line for line in out.splitlines() if line.strip() and not line.startswith(('#', ' '))}
    assert '500' in lines['main-minor'] and '900' in lines['main-minor']
    assert '800' in lines['balanced_800']
    # 右左折率は，使っているテンプレートの比（左折:直進:右折）を出す
    assert '1:3:1' in lines['per_intersection_1-7']


def test_show_inflows_by_road(capsys):
    code, out = run(capsys, 'show', '7-4-1', 'main-minor')
    assert code == 0
    road_5 = next(line for line in out.splitlines() if line.split()[:1] == ['5'])
    # 道路 5 は交差点 1 の流入道路 1 で，900 台/時
    assert road_5.split()[1:4] == ['1', '1', '900']


def test_show_turn_ratios_by_road(capsys):
    code, out = run(capsys, 'show', '9-4-1', 'all_3')
    assert code == 0
    rows = [line.split() for line in out.splitlines() if line.split()[:1] and line.split()[0].isdigit()]
    assert len(rows) == 9 * 4
    assert all(row[2] == '3' and row[3] == '1:3:1' for row in rows)


def test_show_unknown_pattern_lists_available(capsys):
    code, out = run(capsys, 'show', '7-4-1', 'no_such_pattern')
    assert code == 2
    assert 'main-minor' in out and 'per_intersection_1-7' in out


def test_check_real_layouts_pass(capsys):
    code, out = run(capsys, 'check')
    assert code == 0
    assert 'NG' not in out


def test_check_reports_broken_pattern(tmp_path, capsys):
    layout_root = tmp_path / 'layout'
    shutil.copytree(LAYOUT_ROOT / 'isolated' / '1-4-1', layout_root / 'isolated' / '1-4-1')
    (layout_root / 'isolated' / '1-4-1' / 'demand' / 'inflows' / 'broken.yaml').write_text(
        'description: 壊れたパターン\nroads: {999: 100}\n', encoding='utf-8'
    )
    code = main(['check', '1-4-1', '--layout-root', str(layout_root)])
    out = capsys.readouterr().out
    assert code == 1
    assert 'broken' in out and 'NG' in out
    assert '999' in out
