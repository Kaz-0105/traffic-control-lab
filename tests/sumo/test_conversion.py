"""netconvert で実際に変換するテスト（uv run pytest -m sumo）。"""
from pathlib import Path

import pytest

from libs.layout import findLayoutDirPath
from objects.simulator.backends.sumo.conversion import convertLayout, parseSumoNet
from tests.helpers.make_single_road_layout import make_single_road_layout

ROOT_DIR_PATH = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.sumo


def test_convert_single_intersection_and_reuse_cache(tmp_path):
    layout_dir_path = findLayoutDirPath(ROOT_DIR_PATH / 'layout', '1-4-1')

    result = convertLayout(layout_dir_path, tmp_path, ROOT_DIR_PATH)
    record = result['record']

    assert record['num_signal_controllers'] == 1
    assert record['num_signal_links'] == 12
    assert record['phase_conflicts'] == []
    assert result['net'].exists()

    mtime = result['net'].stat().st_mtime
    again = convertLayout(layout_dir_path, tmp_path, ROOT_DIR_PATH)
    assert again['dir'] == result['dir']
    assert again['net'].stat().st_mtime == mtime


def test_convert_layout_with_single_road_between_intersections(tmp_path):
    """交差点の間の道路が 1 本の形（docs/design/single-road-between-intersections.md）。"""
    layout_dir_path = make_single_road_layout(
        findLayoutDirPath(ROOT_DIR_PATH / 'layout', '9-4-1'), tmp_path / '9-4-1-single-road')

    result = convertLayout(layout_dir_path, tmp_path / 'cache', ROOT_DIR_PATH)
    record = result['record']

    assert record['num_signal_controllers'] == 9
    assert record['num_signal_links'] == 108
    assert record['num_unsignalled_links'] == 0
    assert record['phase_conflicts'] == []
    # 今の 9-4-1 では，約 1 m の流出道路が 0.2〜1.5 m の edge として残る
    lanes = parseSumoNet(result['net'])['lanes']
    assert min(lane['length'] for lane in lanes.values() if not lane['edge'].startswith(':')) > 5
