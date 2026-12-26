"""分析でバックエンド（Vissim / SUMO）の結果を分けて読む・出すテスト。"""
from pathlib import Path

from analysis import DATA_DIR
from analysis.__main__ import backendDataDir, backendOutputDir


def test_vissim_uses_data_dir_as_is():
    assert backendDataDir('vissim', None) == DATA_DIR.resolve()
    assert backendOutputDir('vissim', DATA_DIR / 'analysis' / 'reports' / 'x', None) is None


def test_sumo_reads_and_writes_under_data_sumo():
    assert backendDataDir('sumo', None) == (DATA_DIR / 'sumo').resolve()
    assert backendOutputDir('sumo', DATA_DIR / 'analysis' / 'reports' / 'x', None) == DATA_DIR / 'sumo' / 'analysis' / 'reports' / 'x'


def test_explicit_paths_win(tmp_path):
    assert backendDataDir('sumo', str(tmp_path)) == tmp_path.resolve()
    assert backendOutputDir('sumo', DATA_DIR / 'analysis' / 'reports' / 'x', str(tmp_path)) == tmp_path.resolve()


def test_report_outside_data_dir_gets_backend_suffix(tmp_path):
    assert backendOutputDir('sumo', tmp_path / 'paper', None) == tmp_path / 'paper_sumo'
