"""`config.config` の実験の指定（レイアウト・流入・右左折率）と結果の保存先のテスト。"""
import copy
from pathlib import Path

import pytest
import yaml

from config.config import Config, performanceMetricsDirPath

ROOT_DIR_PATH = Path(__file__).resolve().parents[3]


@pytest.fixture
def config_yaml():
    with open(ROOT_DIR_PATH / 'config' / 'config.yaml', encoding='utf-8') as f:
        return yaml.safe_load(f)


def test_turn_ratio_is_read_from_experiment(config_yaml):
    config_yaml = copy.deepcopy(config_yaml)
    config_yaml['experiment'].update(layout='9-4-1', inflow='balanced_800', turn_ratio='all_3')

    simulator_info = Config._normalizeConfigYaml(config_yaml)['simulator']

    assert simulator_info['layout_name'] == '9-4-1'
    assert simulator_info['inflow_name'] == 'balanced_800'
    assert simulator_info['turn_ratio_name'] == 'all_3'


def test_missing_turn_ratio_is_none(config_yaml):
    # 書いていないときは None にしておき，レイアウトを読むときにパターンの一覧を出してエラーにする
    config_yaml = copy.deepcopy(config_yaml)
    config_yaml['experiment'].pop('turn_ratio', None)

    assert Config._normalizeConfigYaml(config_yaml)['simulator']['turn_ratio_name'] is None


def test_performance_metrics_dir_has_turn_ratio_level(tmp_path):
    simulator_info = {'layout_name': '9-4-1', 'turn_ratio_name': 'all_3', 'inflow_name': 'balanced_800'}

    assert performanceMetricsDirPath(tmp_path / 'data', simulator_info) == (
        tmp_path / 'data' / 'performance_metrics' / '9-4-1' / 'all_3' / 'balanced_800'
    )
