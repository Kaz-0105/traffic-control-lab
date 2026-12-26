"""記録した Vissim の道路網（tests/fixtures/vissim_net/<レイアウト名>.json）から，偽の `Net` と Network を作る。

JSON は tests/helpers/record_vissim_net.py で Vissim から書き出したもの。
初期化（オブジェクトの作成と紐づけ）で読む COM の値だけを持つので，毎ステップの更新には使えない。
"""
import json
import re
from pathlib import Path

import pandas as pd

from libs.demand import INFLOWS, TURN_RATIOS, listPatternIds, resolveDemand
from libs.layout import findLayoutDirPath
from objects.network.network import Network
from objects.network.speed_plan import normalizeTrafficSettings, readVehicleMix
from objects.simulator.simulator_port import FakeAdapter
from tests.fakes.stubs import StubConfig, StubObject
from tests.fakes.vissim_com import FakeCom, InlineExecutor

ROOT_DIR_PATH = Path(__file__).resolve().parents[2]
VISSIM_NET_DIR_PATH = ROOT_DIR_PATH / 'tests' / 'fixtures' / 'vissim_net'


class FakeComList:
    """`GetAll()` / `GetMultipleAttributes()` / `Count` を持つ COM のコレクション。"""

    def __init__(self, elements):
        self.elements = list(elements)

    def GetAll(self):
        return tuple(self.elements)

    def GetMultipleAttributes(self, attributes):
        return tuple(tuple(element.attributes[attribute] for attribute in attributes) for element in self.elements)

    @property
    def Count(self):
        return len(self.elements)


def _com(info):
    """{属性名: 値, 子の名前: list} から FakeCom を作る。"""
    attributes = {}
    children = {}
    for name, value in info.items():
        if isinstance(value, list):
            children[name] = FakeComList(_com(element) for element in value)
        else:
            attributes[name] = value
    return FakeCom(attributes, **children)


def load_fake_net(layout_name):
    """記録した JSON から，`vissim.com.Net` の代わりになる FakeCom を作る。"""
    with open(VISSIM_NET_DIR_PATH / f"{layout_name}.json", 'r', encoding='utf-8') as f:
        net_info = json.load(f)

    return FakeCom(**{
        name: FakeComList(_com(element) for element in elements)
        for name, elements in net_info.items()
    })


# 制御手法ごとの設定（SignalController / SignalGroup の deque の長さを決める値だけ）
CONTROL_METHOD_INFO_MAP = {
    'drl': ('drl_info', {'duration_steps': 9, 'framework': {'type': 'apex'}}),
    'mpc': ('mpc_info', {'remained_steps': 3, 'utilize_steps': 5}),
    'scoot': ('scoot_info', {}),
    'scoot_legacy': ('scoot_legacy_info', {'limits': {'cycle': {'max': 120}, 'split': {'min': 7}}}),
    'max_pressure': ('max_pressure_info', {'decision_steps': 4}),
}


def _read_csv(path):
    with open(path, 'r', encoding='utf-8', newline='') as f:
        return pd.read_csv(f, index_col=False)


def list_inflow_names(layout_name):
    """レイアウトにある流入パターンの名前（名前の順）。"""
    return listPatternIds(findLayoutDirPath(ROOT_DIR_PATH / 'layout', layout_name), INFLOWS)


def make_topology_config(layout_name, control_method, inflow_name=None, turn_ratio_name=None):
    """道路網の初期化で読む設定だけを持つ StubConfig。CSV と需要のパターンは `Config` と同じ場所から読む。

    inflow_name / turn_ratio_name: 需要のパターン。省略すると名前の順で最初のもの。
    """
    layout_dir_path = findLayoutDirPath(ROOT_DIR_PATH / 'layout', layout_name)
    inflow_name = inflow_name or listPatternIds(layout_dir_path, INFLOWS)[0]
    turn_ratio_name = turn_ratio_name or listPatternIds(layout_dir_path, TURN_RATIOS)[0]
    inflow_volume_map, turn_ratio_template_map = resolveDemand(layout_dir_path, ROOT_DIR_PATH, inflow_name, turn_ratio_name)
    meta_dir_path = ROOT_DIR_PATH / 'config' / 'meta'

    def num_roads_map(dir_path, prefix):
        return {
            int(re.match(rf"{prefix}_(\d+).csv", path.name)[1]): _read_csv(path)
            for path in dir_path.glob(f"{prefix}_*.csv")
        }

    info_name, info = CONTROL_METHOD_INFO_MAP[control_method]
    return StubConfig(**{
        'simulator_info': {
            'control_method': control_method, 'num_red_steps': 2,
            'inflow_name': inflow_name, 'turn_ratio_name': turn_ratio_name,
        },
        info_name: info,
        'roads_df': _read_csv(layout_dir_path / 'roads.csv'),
        'road_link_tags_df': _read_csv(layout_dir_path / 'road_link_tags.csv'),
        'intersections_df': _read_csv(layout_dir_path / 'intersections.csv'),
        'intersection_road_tags_df': _read_csv(layout_dir_path / 'intersection_road_tags.csv'),
        'inflow_volume_map': inflow_volume_map,
        'turn_ratio_template_map': turn_ratio_template_map,
        'turn_ratio_df_map': num_roads_map(meta_dir_path / 'turn_ratio', 'turn_ratio'),
        'phases_df_map': num_roads_map(meta_dir_path / 'phases', 'phases'),
        'layout_dir_path': layout_dir_path,
        'traffic_info': normalizeTrafficSettings(None),
        'vehicle_mix': readVehicleMix(meta_dir_path / 'vehicles.csv'),
    })


def make_network(layout_name, control_method='mpc', adapter=None, inflow_name=None, turn_ratio_name=None):
    """道路網を作る前の Network（Vissim なし）。`network.buildTopology()` で道路網を作る。

    adapter: シミュレーターのポート。省略すると FakeAdapter（初期化の値だけを持つ）。
    毎ステップの値を返すときは tests.fakes.replay.ReplayAdapter を渡す。
    inflow_name / turn_ratio_name: 需要のパターン。省略すると名前の順で最初のもの。
    """
    config = make_topology_config(layout_name, control_method, inflow_name, turn_ratio_name)
    inflow_name = config.get('simulator_info')['inflow_name']

    network = Network.__new__(Network)
    network.config = config
    network.executor = InlineExecutor()
    network.com = load_fake_net(layout_name)
    if adapter is None:
        adapter = FakeAdapter()
    adapter.network = network.com
    network.vissim = StubObject(simulator_port=adapter)
    network.simulation = StubObject(inflow_name=inflow_name, time_step=1, current_time=0)
    network.control_method = control_method
    if control_method == 'drl':
        network.drl_framework = 'apex'
    return network
