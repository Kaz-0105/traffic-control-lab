"""config.yaml の公開の形 → 内部の形の変換のテスト（docs/design/config-structure-migration.md）。

保存先（data/drl/simulator_* / config_*，data/performance_metrics/...）は内部の形で比べるので，
新しい形（experiment / simulation / controller / outputs）から変換した内部の設定が，
移行前の形（simulator / drl / mpc / ... / save）と同じであることを確かめる。

fixture は tests/fixtures/config/ にある。
- legacy_config.yaml: 移行前の config/config.yaml（4d2f6631a の 1 つ前）
- config.yaml: 新しい形。値は legacy_config.yaml と同じで，移行のあとで足した項目を含む
"""
import copy
from pathlib import Path

import pytest
import yaml

from config.config import DRL_PUBLIC_TO_INTERNAL_KEYS, Config
from libs.errors import ErrorCode, SimulatorError

ROOT_DIR_PATH = Path(__file__).resolve().parents[3]
FIXTURE_DIR_PATH = ROOT_DIR_PATH / 'tests' / 'fixtures' / 'config'
METHODS = ['drl', 'mpc', 'scoot', 'scoot_legacy', 'max_pressure']

# 移行のあとで足した項目（移行前の形にはない）
ADDED_SIMULATOR_KEYS = ('turn_ratio_name', 'backend', 'sumo')
ADDED_DRL_KEYS = ('action_phases',)
ADDED_DRL_STATE_KEYS = ('downstream',)
ADDED_MAX_PRESSURE_KEYS = ('pressure_type', 'vehicle_gap')


def readYaml(path):
    return yaml.safe_load(path.read_text(encoding='utf-8'))


def newConfig(method='drl'):
    config_yaml = readYaml(FIXTURE_DIR_PATH / 'config.yaml')
    config_yaml['controller']['type'] = method
    return config_yaml


def legacyConfig(method='drl'):
    config_yaml = readYaml(FIXTURE_DIR_PATH / 'legacy_config.yaml')
    config_yaml['simulator']['control_method'] = method
    return config_yaml


def withoutKeys(info, keys):
    info = copy.deepcopy(info)
    for key in keys:
        info.pop(key, None)
    return info


def keyShape(value):
    """値を除いた入れ子のキーの形。"""
    if isinstance(value, dict):
        return {key: keyShape(child) for key, child in value.items()}
    return None


def findKeys(value, name, path=''):
    """入れ子の辞書の中で，キーが name の場所の一覧。"""
    found = []
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f'{path}.{key}' if path else str(key)
            if key == name:
                found.append(child_path)
            found += findKeys(child, name, child_path)
    return found


@pytest.mark.parametrize('method', METHODS)
def test_new_and_legacy_give_same_simulator_and_save(method):
    normalized = Config._normalizeConfigYaml(newConfig(method))
    legacy = Config._normalizeConfigYaml(legacyConfig(method))

    assert withoutKeys(normalized['simulator'], ADDED_SIMULATOR_KEYS) == legacy['simulator']
    assert normalized['save'] == legacy['save']


@pytest.mark.parametrize('method', METHODS)
def test_only_selected_method_section_is_kept(method):
    normalized = Config._normalizeConfigYaml(newConfig(method))

    assert set(normalized) == {'simulator', 'save', 'traffic', method}


def test_new_and_legacy_give_same_drl_section():
    normalized = Config._normalizeConfigYaml(newConfig('drl'))['drl']
    legacy = Config._normalizeConfigYaml(legacyConfig('drl'))['drl']

    normalized = withoutKeys(normalized, ADDED_DRL_KEYS)
    normalized['state'] = withoutKeys(normalized['state'], ADDED_DRL_STATE_KEYS)
    assert normalized == legacy


@pytest.mark.parametrize('method', ['mpc', 'scoot', 'scoot_legacy', 'max_pressure'])
def test_new_and_legacy_give_same_method_section(method):
    normalized = Config._normalizeConfigYaml(newConfig(method))
    legacy = Config._normalizeConfigYaml(legacyConfig(method))

    added_keys = ADDED_MAX_PRESSURE_KEYS if method == 'max_pressure' else ()
    assert withoutKeys(normalized[method], added_keys) == legacy[method]


@pytest.mark.parametrize('method', ['mpc', 'scoot', 'scoot_legacy'])
def test_enabled_switches_become_flg(method):
    section = Config._normalizeConfigYaml(newConfig(method))[method]

    assert findKeys(section, 'enabled') == []
    assert findKeys(section, 'flg') != []


def test_drl_interval_stopping_and_episode_priority_reset():
    config_yaml = newConfig('drl')
    drl = config_yaml['controller']['drl']
    drl['stopping'] = {'type': 'interval', 'episodes': 40, 'interval': 100}
    drl['algorithm']['apex']['buffer']['priority']['reset'] = {'type': 'episode', 'interval': 10}

    normalized = Config._normalizeConfigYaml(config_yaml)['drl']

    assert normalized['stop'] == {'type': 'interval', 'episode': 40, 'interval': 100}
    assert normalized['framework']['apex']['buffer']['priority']['reset'] == {
        'type': 'episode', 'episode': {'interval': 10},
    }


def test_runtime_switches_become_flg():
    config_yaml = newConfig('drl')
    config_yaml['simulation']['runtime'] = {'debug_enabled': True, 'config_reload_enabled': True}

    simulator_info = Config._normalizeConfigYaml(config_yaml)['simulator']

    assert simulator_info['debug'] == {'flg': True}
    assert simulator_info['config_change'] == {'flg': True}


@pytest.mark.parametrize('method', METHODS)
def test_project_config_has_same_shape_as_fixture(method):
    """config/config.yaml の値を変えても通る。キーを足す・消す・名前を変えたら，fixture も直す。"""
    project = readYaml(ROOT_DIR_PATH / 'config' / 'config.yaml')
    project['controller']['type'] = method

    project_shape = keyShape(Config._normalizeConfigYaml(project))
    fixture_shape = keyShape(Config._normalizeConfigYaml(newConfig(method)))
    assert project_shape == fixture_shape


@pytest.mark.parametrize('legacy_key', ['simulator', 'drl', 'mpc', 'scoot', 'scoot_legacy', 'max_pressure', 'save'])
def test_new_config_with_legacy_key_is_error(legacy_key):
    config_yaml = newConfig('drl')
    config_yaml[legacy_key] = legacyConfig('drl')[legacy_key]

    with pytest.raises(SimulatorError) as error:
        Config._normalizeConfigYaml(config_yaml)

    assert error.value.code == ErrorCode.CONFIG_PARSE
    assert legacy_key in str(error.value)


@pytest.mark.parametrize('new_key', ['simulation', 'controller', 'outputs'])
def test_legacy_config_with_new_key_is_error(new_key):
    config_yaml = legacyConfig('drl')
    config_yaml[new_key] = newConfig('drl')[new_key]

    with pytest.raises(SimulatorError) as error:
        Config._normalizeConfigYaml(config_yaml)

    assert error.value.code == ErrorCode.CONFIG_PARSE
    assert new_key in str(error.value)


def test_unmixed_configs_are_not_errors():
    Config._normalizeConfigYaml(newConfig('drl'))
    Config._normalizeConfigYaml(legacyConfig('drl'))


def test_drl_key_map_matches_both_forms():
    """DRL_PUBLIC_TO_INTERNAL_KEYS の名前が，公開の形と内部の形の DRL の節に実際にある。"""
    public_drl = newConfig('drl')['controller']['drl']
    internal_drl = Config._normalizeConfigYaml(newConfig('drl'))['drl']

    assert set(DRL_PUBLIC_TO_INTERNAL_KEYS) <= set(public_drl)
    assert set(DRL_PUBLIC_TO_INTERNAL_KEYS.values()) <= set(internal_drl)
    # 対応に入れていない名前は，公開と内部で同じ（augmentation は形が変わるので別に変換する）
    renamed = set(DRL_PUBLIC_TO_INTERNAL_KEYS) | {'augmentation'}
    assert set(public_drl) - renamed == set(internal_drl) - set(DRL_PUBLIC_TO_INTERNAL_KEYS.values()) - {'data_augmentation'}
