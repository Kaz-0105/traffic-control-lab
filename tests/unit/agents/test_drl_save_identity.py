"""DRL の保存先（data/drl/simulator_*）を選ぶ設定の同一性のテスト。

simulation.backend を足しても，Vissim の過去の学習データと同じ simulator_* が選ばれること（D9）。
"""
from config.config import DEFAULT_SUMO_SETTINGS
from objects.controllers.drl.master_agents import drlDataDirPath, drlSimulatorIdentity

SIMULATOR_INFO = {
    'control_method': 'drl', 'seed': 1, 'layout_name': '7-4-1', 'inflow_name': 'balanced_800',
    'simulation_time': 500, 'time_step': 2, 'num_red_steps': 1, 'max_workers': 7,
    'debug': {'flg': False}, 'config_change': {'flg': False},
}


def test_identity_ignores_backend_settings_for_vissim():
    with_backend = {**SIMULATOR_INFO, 'backend': 'vissim', 'sumo': DEFAULT_SUMO_SETTINGS}

    assert drlSimulatorIdentity(with_backend) == drlSimulatorIdentity(SIMULATOR_INFO) == {'time_step': 2, 'num_red_steps': 1}


def test_identity_ignores_turn_ratio():
    # 右左折率は流入と同じく学習データの保存先を分けない（過去の学習データと同じ simulator_* を選ぶ）
    assert drlSimulatorIdentity({**SIMULATOR_INFO, 'turn_ratio_name': 'all_3'}) == drlSimulatorIdentity(SIMULATOR_INFO)


def test_drl_data_dir_is_separated_for_sumo(tmp_path):
    assert drlDataDirPath(tmp_path, {**SIMULATOR_INFO, 'backend': 'vissim'}) == tmp_path / 'data' / 'drl'
    assert drlDataDirPath(tmp_path, SIMULATOR_INFO) == tmp_path / 'data' / 'drl'
    assert drlDataDirPath(tmp_path, {**SIMULATOR_INFO, 'backend': 'sumo'}) == tmp_path / 'data' / 'sumo' / 'drl'
