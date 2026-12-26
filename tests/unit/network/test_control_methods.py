"""制御手法の表（objects/controllers/control_methods.py）のテスト。"""
import pytest

from objects.controllers.control_methods import (
    CONTROL_METHODS, checkDrlFramework, getControlMethod, getFutureSteps, resetControllerAttrs,
)
from tests.fakes.stubs import StubConfig, StubObject

INFO_MAP = {
    'drl_info': {'duration_steps': 9},
    'mpc_info': {'remained_steps': 3, 'utilize_steps': 5},
    'scoot_legacy_info': {'limits': {'cycle': {'max': 120}, 'split': {'min': 7}}},
    'max_pressure_info': {'decision_steps': 4},
}


@pytest.mark.parametrize('control_method, expected', [
    ('drl', 10), ('bc', 10), ('mpc', 8), ('scoot', 2), ('scoot_legacy', 99), ('max_pressure', 5),
])
def test_future_steps(control_method, expected):
    config = StubConfig(simulator_info={'control_method': control_method}, **INFO_MAP)
    assert getFutureSteps(config) == expected


def test_unknown_control_method_is_not_supported():
    with pytest.raises(NotImplementedError):
        getControlMethod('fixed_time')


@pytest.mark.parametrize('control_method', ['drl', 'mpc', 'scoot', 'scoot_legacy', 'max_pressure'])
@pytest.mark.parametrize('scope', ['intersection', 'signal_controller'])
def test_reset_controller_attrs(control_method, scope):
    network = StubObject(control_method=control_method, drl_framework='apex')
    attrs = getattr(CONTROL_METHODS[control_method], f'{scope}_controller_attrs')
    element = StubObject(**{attr: object() for attr in attrs})

    resetControllerAttrs(element, network, scope)

    assert all(getattr(element, attr) is None for attr in attrs)


def test_reset_drl_intersection_clears_master_agent():
    network = StubObject(control_method='drl', drl_framework='apex')
    element = StubObject(master_agent=object(), local_agent=object())

    resetControllerAttrs(element, network, 'intersection')

    assert element.master_agent is None and element.local_agent is None


def test_reset_rejects_bc():
    network = StubObject(control_method='bc')
    with pytest.raises(NotImplementedError):
        resetControllerAttrs(StubObject(), network, 'signal_controller')


# --- 制御器の生成・実行関数・計算時間の取得元 ---

@pytest.mark.parametrize('name', list(CONTROL_METHODS))
def test_every_method_has_builder_and_runner(name):
    method = CONTROL_METHODS[name]
    assert callable(method.build_controllers)
    assert method.runner.startswith('_run')
    code, message = method.run_error
    assert code.startswith('CTL-') and message


def test_runners_are_simulation_methods():
    from objects.simulator.simulation import Simulation

    for method in CONTROL_METHODS.values():
        assert callable(getattr(Simulation, method.runner))


@pytest.mark.parametrize('name, records', [
    ('drl', True), ('mpc', True), ('bc', True), ('scoot', False), ('scoot_legacy', False), ('max_pressure', False),
])
def test_records_calc_time_follows_calc_time_source(name, records):
    method = CONTROL_METHODS[name]
    assert (method.calc_time_source is not None) is records
    assert method.records_calc_time is records


# --- drl だけの処理の性質と drl_framework の確認 ---

@pytest.mark.parametrize('name, learns', [
    ('drl', True), ('mpc', False), ('bc', False), ('scoot', False), ('scoot_legacy', False), ('max_pressure', False),
])
def test_only_drl_learns_and_records_reward(name, learns):
    method = CONTROL_METHODS[name]
    assert method.learns is learns
    assert method.records_reward is learns


def _drlConfig(control_method, framework):
    return StubConfig(
        simulator_info={'control_method': control_method},
        drl_info={'framework': {'type': framework}},
    )


def test_check_drl_framework_accepts_apex():
    checkDrlFramework(_drlConfig('drl', 'apex'))


def test_check_drl_framework_rejects_other_framework():
    with pytest.raises(NotImplementedError, match='rainbow'):
        checkDrlFramework(_drlConfig('drl', 'rainbow'))


@pytest.mark.parametrize('name', ['mpc', 'scoot', 'scoot_legacy', 'max_pressure'])
def test_check_drl_framework_ignores_other_methods(name):
    # drl 以外は drl_info の framework を見ない
    checkDrlFramework(_drlConfig(name, 'rainbow'))
