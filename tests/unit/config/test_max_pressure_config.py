"""max_pressure の設定のうち，結果の置き場（config_*）の比較に使う部分のテスト。"""
from pathlib import Path

import yaml

from config.config import Config

ROOT_DIR_PATH = Path(__file__).resolve().parents[3]
OLD_INFO = {'decision_steps': 5, 'count_type': 'all', 'phases': {'4-road': 4}}


def test_standard_is_saved_in_the_same_form_as_before():
    # pressure_type がなかったころの結果と同じ config_* を使う
    assert Config._savedMaxPressureInfo({**OLD_INFO, 'pressure_type': 'standard', 'vehicle_gap': 2.5}) == OLD_INFO
    assert Config._savedMaxPressureInfo(OLD_INFO) == OLD_INFO


def test_movable_is_saved_with_its_settings():
    info = {**OLD_INFO, 'pressure_type': 'movable', 'vehicle_gap': 2.5}
    assert Config._savedMaxPressureInfo(info) == info


def test_default_is_movable():
    config_yaml = yaml.safe_load((ROOT_DIR_PATH / 'config' / 'config.yaml').read_text(encoding='utf-8'))
    assert config_yaml['controller']['max_pressure']['pressure_type'] == 'movable'
