"""SUMO のバックエンドで main.py と同じ流れを回すテスト（uv run pytest -m sumo）。

設定・レイアウト・結果・変換のキャッシュは tmp_path に作るので，config.yaml と data/ は変わらない。
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from libs.demand import TURN_RATIOS, onlyPatternId
from libs.result_store import readIntersections

ROOT_DIR_PATH = Path(__file__).resolve().parents[2]
SIMULATION_SECONDS = 200

pytestmark = pytest.mark.sumo


def make_root(root_dir_path, layout_name, inflow_name, method, turn_ratio_name=None):
    """turn_ratio_name を省略すると，レイアウトにある 1 つだけの右左折率のパターンを使う。"""
    layout_dir_path = next(path for path in (ROOT_DIR_PATH / 'layout').glob(f'*/{layout_name}') if path.is_dir())
    turn_ratio_name = turn_ratio_name or onlyPatternId(layout_dir_path, TURN_RATIOS)
    shutil.copytree(ROOT_DIR_PATH / 'config' / 'meta', root_dir_path / 'config' / 'meta')
    config = yaml.safe_load((ROOT_DIR_PATH / 'config' / 'config.yaml').read_text(encoding='utf-8'))
    config['experiment'].update(layout=layout_name, inflow=inflow_name, turn_ratio=turn_ratio_name)
    config['simulation']['duration_seconds'] = SIMULATION_SECONDS
    config['simulation']['backend'] = 'sumo'
    config['simulation']['runtime']['config_reload_enabled'] = False
    config['controller']['type'] = method
    (root_dir_path / 'config' / 'config.yaml').write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8',
    )
    shutil.copytree(layout_dir_path, root_dir_path / 'layout' / layout_dir_path.parent.name / layout_name)


def run(root_dir_path):
    environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': ''}
    return subprocess.run(
        [sys.executable, '-m', 'tests.vissim.run_simulator', str(root_dir_path)],
        cwd=ROOT_DIR_PATH, env=environment, capture_output=True, text=True, timeout=600,
    )


def test_max_pressure_on_single_intersection(tmp_path):
    make_root(tmp_path, '1-4-1', 'balanced_800', 'max_pressure')

    result = run(tmp_path)

    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    summary = next(line for line in result.stdout.splitlines() if line.startswith('sumo:'))
    assert "'teleports': 0" in summary and "'collisions': 0" in summary
    assert 'connectors used 16/16' in summary

    assert not (tmp_path / 'data' / 'performance_metrics').exists()  # Vissim の保存先は使わない
    result_paths = list((tmp_path / 'data' / 'sumo' / 'performance_metrics').rglob('intersections.parquet'))
    assert len(result_paths) == 1
    frame = readIntersections(result_paths[0].parent)[1]
    assert frame['time'].max() >= SIMULATION_SECONDS - 10
    assert frame['phase'].nunique() == 4
    assert frame['outflow'].sum() > 0
