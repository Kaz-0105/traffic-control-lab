"""simulation.traffic（希望速度・右左折の速度の設定）の読み込みのテスト（docs/design/unify-speed-settings.md）。"""
from pathlib import Path

import pytest
import yaml

from config.config import Config
from objects.controllers.drl.master_agents import drlSimulatorIdentity
from objects.network.speed_plan import DEFAULT_TRAFFIC_SETTINGS, normalizeTrafficSettings

ROOT_DIR_PATH = Path(__file__).resolve().parents[3]


def project_config_yaml():
    return yaml.safe_load((ROOT_DIR_PATH / 'config' / 'config.yaml').read_text(encoding='utf-8'))


def test_project_config_has_traffic_settings():
    traffic = project_config_yaml()['simulation']['traffic']
    assert normalizeTrafficSettings(traffic) == {
        'desired_speed_offset_kmh': (-2.0, 8.0),
        'turn_lateral_acceleration': 3.0,
    }


def test_normalized_config_keeps_traffic_outside_simulator_info():
    normalized = Config._normalizeConfigYaml(project_config_yaml())
    assert normalized['traffic'] == project_config_yaml()['simulation']['traffic']
    assert 'traffic' not in normalized['simulator']
    # DRL の保存先（data/drl/simulator_*）を選ぶ比較に入らない
    assert 'traffic' not in drlSimulatorIdentity(normalized['simulator'])


def test_traffic_settings_default_when_omitted():
    assert normalizeTrafficSettings(None) == {
        'desired_speed_offset_kmh': tuple(DEFAULT_TRAFFIC_SETTINGS['desired_speed_offset_kmh']),
        'turn_lateral_acceleration': DEFAULT_TRAFFIC_SETTINGS['turn_lateral_acceleration'],
    }


@pytest.mark.parametrize('traffic', [
    {'desired_speed_offset_kmh': [8, -2]},
    {'turn_lateral_acceleration': 0},
    {'unknown_key': 1},
])
def test_traffic_settings_reject_invalid_values(traffic):
    with pytest.raises(ValueError):
        normalizeTrafficSettings(traffic)
