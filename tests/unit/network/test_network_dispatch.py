"""Network が制御手法ごとに作る制御器・計算時間の取得元・保存の振り分けの特性テスト。

制御器のクラスは記録用の偽物に差し替える。差し替えは，制御器の定義元のモジュールと
`objects.network.network` の両方に行う（どちらから参照されても同じ偽物になるように）。
"""
import importlib

import pandas as pd
import pytest

from objects.network.network import Network
from tests.fakes.stubs import StubConfig, StubObject

# 差し替える制御器: (定義元のモジュール, クラス名)
CONTROLLER_CLASSES = [
    ('objects.controllers.drl.master_agents', 'MasterAgents'),
    ('objects.controllers.drl.local_agents', 'LocalAgents'),
    ('objects.controllers.mpc.mpc_controllers', 'MpcControllers'),
    ('objects.controllers.bc.bc_buffers', 'BcBuffers'),
    ('objects.controllers.bc.bc_agent', 'BcAgent'),
    ('objects.controllers.scoot.scoot_controllers', 'ScootControllers'),
    ('objects.controllers.scoot_legacy.scoot_legacy_controllers', 'ScootLegacyControllers'),
    ('objects.controllers.max_pressure.max_pressure_controllers', 'MaxPressureControllers'),
]


def _makeFake(class_name):
    class Fake:
        def __init__(self, *args, entry='__init__'):
            self.class_name = class_name
            self.entry = entry
            self.args = args

        @classmethod
        def fromNetwork(cls, *args):
            return cls(*args, entry='fromNetwork')

    Fake.__name__ = class_name
    return Fake


@pytest.fixture
def fake_controllers(monkeypatch):
    network_module = importlib.import_module('objects.network.network')
    for module_name, class_name in CONTROLLER_CLASSES:
        fake = _makeFake(class_name)
        monkeypatch.setattr(importlib.import_module(module_name), class_name, fake)
        monkeypatch.setattr(network_module, class_name, fake, raising=False)


DEVICE = object()

CONTROLLER_ATTRS = [
    'master_agents', 'local_agents', 'mpc_controllers', 'bc_buffers', 'bc_agent',
    'scoot_controllers', 'scoot_legacy_controllers', 'max_pressure_controllers',
]


def _makeNetwork(control_method, bc_flg=False):
    network = Network.__new__(Network)
    network.control_method = control_method
    network.drl_framework = 'apex'
    network.vissim = StubObject(device=DEVICE)
    network.config = StubConfig(mpc_info={'bc_buffer': {'flg': bc_flg}})
    return network


def _controllers(network):
    """network が持つ制御器を 属性名 → (クラス名, 入口, 引数) で返す。"""
    controllers = {}
    for attr in CONTROLLER_ATTRS:
        if attr in network.__dict__:
            controller = network.__dict__[attr]
            controllers[attr] = (controller.class_name, controller.entry, controller.args)
    return controllers


@pytest.mark.parametrize('control_method, expected', [
    ('drl', {
        'master_agents': ('MasterAgents', '__init__', 'device'),
        'local_agents': ('LocalAgents', 'fromNetwork', 'device'),
    }),
    ('mpc', {'mpc_controllers': ('MpcControllers', 'fromNetwork', None)}),
    ('scoot', {'scoot_controllers': ('ScootControllers', '__init__', None)}),
    ('scoot_legacy', {'scoot_legacy_controllers': ('ScootLegacyControllers', '__init__', None)}),
    ('max_pressure', {'max_pressure_controllers': ('MaxPressureControllers', '__init__', None)}),
])
def test_init_controllers_by_control_method(fake_controllers, control_method, expected):
    network = _makeNetwork(control_method)

    network._initControllers()

    controllers = _controllers(network)
    assert set(controllers) == set(expected)
    for attr, (class_name, entry, extra) in expected.items():
        args = (network, DEVICE) if extra == 'device' else (network,)
        assert controllers[attr] == (class_name, entry, args)


@pytest.mark.parametrize('bc_flg', [False, True])
def test_init_mpc_controllers_with_bc_buffer(fake_controllers, bc_flg):
    network = _makeNetwork('mpc', bc_flg=bc_flg)

    network._initControllers()

    assert network.bc_flg is bc_flg
    controllers = _controllers(network)
    if bc_flg:
        assert controllers['bc_buffers'] == ('BcBuffers', '__init__', (network,))
    else:
        assert 'bc_buffers' not in controllers


def test_init_bc_agent(fake_controllers):
    network = _makeNetwork('bc')

    network._initControllers()

    class_name, entry, args = _controllers(network)['bc_agent']
    assert (class_name, entry, args[0]) == ('BcAgent', '__init__', network)
    assert args[1].type in ('cpu', 'cuda')


# --- 計算時間の取得元 ---

class _Syncable(StubObject):
    def __init__(self, **attributes):
        super().__init__(**attributes)
        self.sync_calls = []

    def sync(self, *args, **kwargs):
        self.sync_calls.append((args, kwargs))


def _makeIntersections(controller_attr, record_attr):
    records = {}
    intersections = []
    for intersection_id in (1, 2):
        record_df = pd.DataFrame({'time': [0], 'value': [intersection_id]})
        records[intersection_id] = record_df
        controller = StubObject(**{record_attr: record_df})
        intersections.append(StubObject(id=intersection_id, **{controller_attr: controller}))
    return StubObject(getAll=lambda: intersections), records


def _makeCalcTimeNetwork(control_method, calc_time_flg=True):
    network = Network.__new__(Network)
    network.control_method = control_method
    network.save_flg_map = {'calc_time': calc_time_flg}
    return network


def test_calc_time_records_from_mpc_controllers():
    network = _makeCalcTimeNetwork('mpc')
    network.mpc_controllers = _Syncable()
    network.intersections, records = _makeIntersections('mpc_controller', 'record_df')

    network._makeCalcTimeRecordsMap()

    assert network.mpc_controllers.sync_calls == [(('dataframe',), {})]
    assert network.calc_time_records_map == records


def test_calc_time_records_from_local_agents():
    network = _makeCalcTimeNetwork('drl')
    network.local_agents = _Syncable()
    network.intersections, records = _makeIntersections('local_agent', 'calc_time_record_df')

    network._makeCalcTimeRecordsMap()

    assert network.local_agents.sync_calls == [((), {'type': 'dataframe'})]
    assert network.calc_time_records_map == records


@pytest.mark.parametrize('control_method', ['scoot', 'scoot_legacy', 'max_pressure'])
def test_calc_time_records_are_not_made_for_other_methods(control_method):
    network = _makeCalcTimeNetwork(control_method)

    network._makeCalcTimeRecordsMap()

    assert 'calc_time_records_map' not in network.__dict__


def test_calc_time_records_are_not_made_when_flag_is_off():
    network = _makeCalcTimeNetwork('mpc', calc_time_flg=False)

    network._makeCalcTimeRecordsMap()

    assert 'calc_time_records_map' not in network.__dict__


# --- drl だけの設定の読み込みと保存 ---

def _makeInitPropsNetwork(control_method='drl', simulation_type='train'):
    network = Network.__new__(Network)
    network.vissim = StubObject(root_dir_path='root', layout_dir_path='layout')
    network.config = StubConfig(
        simulator_info={'control_method': control_method, 'inflow_name': 'balanced_800'},
        save_info={'common': {'performance_metrics': {}, 'road_scale_flg': False}},
        save_dir_path_map={'metrics': 'metrics'},
        drl_info={'framework': {'type': 'apex'}, 'simulation_type': simulation_type},
    )
    return network


def test_init_props_reads_drl_info_only_for_drl():
    drl_network = _makeInitPropsNetwork('drl', simulation_type='test')
    drl_network._initProps()
    assert (drl_network.drl_framework, drl_network.drl_simulation_type) == ('apex', 'test')

    mpc_network = _makeInitPropsNetwork('mpc')
    mpc_network._initProps()
    assert 'drl_framework' not in mpc_network.__dict__
    assert 'drl_simulation_type' not in mpc_network.__dict__


def _makeSaveNetwork(monkeypatch, control_method, simulation_type=None):
    network = Network.__new__(Network)
    network.control_method = control_method
    calls = []
    for name in (
        '_makeQueueRecordsMap', '_makeDelayRecordsMap', '_makeSpeedRecordsMap', '_makeOutflowRecordsMap',
        '_makeCalcTimeRecordsMap', '_makePhaseRecordsMap', '_makeRewardRecordsMap', '_saveMetrics',
    ):
        monkeypatch.setattr(network, name, lambda name=name: calls.append(name), raising=False)
    if control_method == 'drl':
        network.drl_framework = 'apex'
        network.drl_simulation_type = simulation_type
        network.master_agents = StubObject(
            update=lambda kind: calls.append(f'master_agents.update:{kind}'),
            save=lambda: calls.append('master_agents.save'),
        )
    return network, calls


MAKE_RECORDS = [
    '_makeQueueRecordsMap', '_makeDelayRecordsMap', '_makeSpeedRecordsMap', '_makeOutflowRecordsMap',
    '_makeCalcTimeRecordsMap', '_makePhaseRecordsMap',
]


@pytest.mark.parametrize('control_method, simulation_type, expected_tail', [
    # train のときはモデルと学習の状態だけを保存し，評価指標は書かない
    ('drl', 'train', ['_makeRewardRecordsMap', 'master_agents.update:session', 'master_agents.save']),
    ('drl', 'test', ['_makeRewardRecordsMap', '_saveMetrics']),
    ('mpc', None, ['_saveMetrics']),
    ('scoot', None, ['_saveMetrics']),
    ('max_pressure', None, ['_saveMetrics']),
])
def test_save_by_control_method(monkeypatch, control_method, simulation_type, expected_tail):
    network, calls = _makeSaveNetwork(monkeypatch, control_method, simulation_type)

    network.save()

    assert calls == MAKE_RECORDS + expected_tail


def test_init_props_rejects_other_drl_framework():
    # drl_framework の確認は起動時（_initProps）に 1 回だけ行う
    network = _makeInitPropsNetwork('drl')
    network.config.drl_info['framework']['type'] = 'rainbow'

    with pytest.raises(NotImplementedError):
        network._initProps()
