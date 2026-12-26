"""`Config._initNumFeaturesMap`（状態量の特徴量の数）と，下流の道路の設定のテスト。"""
import copy

import pytest

from config.config import Config
from objects.controllers.drl.road_observations import downstreamEnabled
from tests.fakes.intersection import load_phases_df

STATE_INFO = {
    'vehicle': {'number': 10, 'position': True, 'speed': True, 'route': True},
    'lane': {'length': True, 'type': True, 'num_vehicles': True},
    'road': {'queue': True, 'delay': True, 'route': True, 'inflow': True},
    'intersection': {'phase': True},
}


def make_config(state_info):
    config = Config.__new__(Config)
    config.drl_info = {'state': copy.deepcopy(state_info)}
    config.phases_df_map = {num_roads: load_phases_df(num_roads) for num_roads in [3, 4, 5]}
    config._initNumFeaturesMap()
    return config


def test_downstream_road_has_road_features_plus_exit_flag():
    config = make_config(STATE_INFO)

    for num_roads in [3, 4, 5]:
        assert config.num_features_map['downstream_road'][num_roads] == config.num_features_map['road'][num_roads] + 1
        assert config.max_num_features_map['downstream_road'][num_roads] == config.max_num_features_map['road'][num_roads] + 1


def test_downstream_key_does_not_change_other_features():
    without = make_config(STATE_INFO)
    with_downstream = make_config({**STATE_INFO, 'downstream': {'enabled': True}})

    for name in ['vehicle', 'lane', 'road', 'intersection']:
        assert with_downstream.num_features_map[name] == without.num_features_map[name]


@pytest.mark.parametrize('state_info, expected', [
    (STATE_INFO, False),  # 下流の設定がない古い設定ファイル
    ({**STATE_INFO, 'downstream': {'enabled': False}}, False),
    ({**STATE_INFO, 'downstream': {'enabled': True}}, True),
])
def test_downstream_enabled(state_info, expected):
    assert downstreamEnabled({'state': state_info}) is expected
