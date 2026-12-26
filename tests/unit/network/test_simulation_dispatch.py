"""Simulation が制御手法ごとに選ぶ実行関数・シード・終了判定の特性テスト。"""
import pytest

from libs.errors import ErrorCode, SimulatorError
from objects.simulator.simulation import Simulation
from tests.fakes.stubs import StubConfig, StubObject

RUNNERS = {
    'drl': ('_runApex', ErrorCode.DRL_RUN),
    'mpc': ('_runMpc', ErrorCode.MPC_RUN),
    'bc': ('_runBc', ErrorCode.BC_RUN),
    'scoot': ('_runScoot', ErrorCode.SCOOT_RUN),
    'scoot_legacy': ('_runScootLegacy', ErrorCode.SCOOT_LEGACY_RUN),
    'max_pressure': ('_runMaxPressure', ErrorCode.MAX_PRESSURE_RUN),
}


def _makeRunSimulation(monkeypatch, control_method, runner=None):
    simulation = Simulation.__new__(Simulation)
    simulation.control_method = control_method
    simulation.drl_framework = 'apex'
    simulation.debug_flg = False
    calls = []
    monkeypatch.setattr(simulation, '_showInfo', lambda type: calls.append(f'_showInfo:{type}'))
    monkeypatch.setattr(simulation, '_getSignalControlAuth', lambda: calls.append('_getSignalControlAuth'))
    for name, _ in RUNNERS.values():
        monkeypatch.setattr(simulation, name, runner or (lambda name=name: calls.append(name)))
    return simulation, calls


@pytest.mark.parametrize('control_method', list(RUNNERS))
def test_run_calls_runner_of_control_method(monkeypatch, control_method):
    simulation, calls = _makeRunSimulation(monkeypatch, control_method)

    simulation.run()

    runner, _ = RUNNERS[control_method]
    assert calls == ['_showInfo:start', '_getSignalControlAuth', runner, '_showInfo:end']


@pytest.mark.parametrize('control_method', list(RUNNERS))
def test_run_attaches_error_code_of_control_method(monkeypatch, control_method):
    def failingRunner():
        raise ValueError('boom')

    simulation, _ = _makeRunSimulation(monkeypatch, control_method, runner=failingRunner)

    with pytest.raises(SimulatorError) as error:
        simulation.run()

    _, code = RUNNERS[control_method]
    assert error.value.code == code


# --- シード ---

def _makeSeedSimulation(control_method, simulation_type=None):
    simulation = Simulation.__new__(Simulation)
    simulation.control_method = control_method
    simulation.drl_simulation_type = simulation_type
    simulation.vissim = StubObject(simulator_port=StubObject(get_simulation_time=lambda: 0))
    simulation.network = StubObject(update=lambda type: None, save=lambda: None)
    simulation.config = StubConfig(simulator_info={'seed': 42})
    return simulation


def test_drl_train_uses_random_seed(monkeypatch):
    monkeypatch.setattr('objects.simulator.simulation.random.randint', lambda low, high: (low, high))
    simulation = _makeSeedSimulation('drl', 'train')

    simulation._updateProps(1)

    assert simulation.seed == (101, 10000)


@pytest.mark.parametrize('control_method, simulation_type', [
    ('drl', 'test'), ('mpc', None), ('bc', None), ('scoot', None), ('scoot_legacy', None), ('max_pressure', None),
])
def test_other_simulations_use_config_seed(control_method, simulation_type):
    simulation = _makeSeedSimulation(control_method, simulation_type)

    simulation._updateProps(1)

    assert simulation.seed == 42


def test_drl_rejects_unknown_simulation_type():
    simulation = _makeSeedSimulation('drl', 'eval')

    with pytest.raises(NotImplementedError):
        simulation._updateProps(1)


# --- 終了判定 ---

def _makeFinishSimulation(control_method, current_time, master_finish_flg=False):
    simulation = Simulation.__new__(Simulation)
    simulation.control_method = control_method
    simulation.current_time = current_time
    simulation.simulation_time = 100
    simulation.network = StubObject(
        drl_framework='apex',
        master_agents=StubObject(finish_flg=master_finish_flg),
    )
    return simulation


@pytest.mark.parametrize('current_time, master_finish_flg, expected', [
    (99, True, False),    # 時間が残っていれば終わらない
    (100, False, False),  # 時間が来ても，master_agents が終わっていなければ終わらない
    (100, True, True),
])
def test_drl_finishes_by_time_and_master_agents(current_time, master_finish_flg, expected):
    simulation = _makeFinishSimulation('drl', current_time, master_finish_flg)
    assert simulation.finish_flg is expected


@pytest.mark.parametrize('control_method', ['mpc', 'bc', 'scoot', 'scoot_legacy', 'max_pressure'])
@pytest.mark.parametrize('current_time, expected', [(99, False), (100, True)])
def test_other_methods_finish_by_time(control_method, current_time, expected):
    simulation = _makeFinishSimulation(control_method, current_time, master_finish_flg=False)
    assert simulation.finish_flg is expected


# --- 表示 ---

@pytest.mark.parametrize('control_method, shows_id', [('drl', True), ('mpc', False), ('max_pressure', False)])
def test_show_start_info_shows_id_only_for_drl(capsys, control_method, shows_id):
    simulation = Simulation.__new__(Simulation)
    simulation.control_method = control_method
    simulation.id = 7

    simulation._showInfo('start')

    assert ('simulation id: 7' in capsys.readouterr().out) is shows_id


# --- drl だけの設定の読み込み ---

def _makeInitPropsSimulation(control_method):
    simulation = Simulation.__new__(Simulation)
    simulation.config = StubConfig(
        simulator_info={
            'control_method': control_method, 'layout_name': '7-4-1', 'inflow_name': 'balanced_800',
            'simulation_time': 100, 'time_step': 1, 'debug': {'flg': False},
        },
        drl_info={'framework': {'type': 'apex'}, 'simulation_type': 'test'},
    )
    return simulation


def test_init_props_reads_drl_info_only_for_drl():
    drl_simulation = _makeInitPropsSimulation('drl')
    drl_simulation._initProps()
    assert (drl_simulation.drl_framework, drl_simulation.drl_simulation_type) == ('apex', 'test')

    mpc_simulation = _makeInitPropsSimulation('mpc')
    mpc_simulation._initProps()
    assert 'drl_framework' not in mpc_simulation.__dict__


def test_init_props_rejects_other_drl_framework():
    # drl_framework の確認は起動時（_initProps）に 1 回だけ行う
    simulation = _makeInitPropsSimulation('drl')
    simulation.config.drl_info['framework']['type'] = 'rainbow'

    with pytest.raises(NotImplementedError):
        simulation._initProps()
