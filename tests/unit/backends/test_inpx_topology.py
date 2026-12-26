""".inpx から作る道路網の記述が，Vissim から記録した値（tests/fixtures/vissim_net/）と一致することのテスト。"""
import json
import math
from pathlib import Path

import pytest

from libs.layout import findLayoutDirPath, getVissimFilePathMap
from objects.simulator.backends.sumo.described_net import DescribedNet
from objects.simulator.backends.sumo.inpx_topology import describeNetwork, readInpx
from tests.fakes.vissim_net import VISSIM_NET_DIR_PATH, make_network

ROOT_DIR_PATH = Path(__file__).resolve().parents[3]


def read_layout(layout_name):
    layout_dir_path = findLayoutDirPath(ROOT_DIR_PATH / 'layout', layout_name)
    return readInpx(getVissimFilePathMap(layout_dir_path)['inpx'])


def assert_same(actual, expected, path=''):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            assert_same(actual[key], expected[key], f'{path}/{key}')
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for index, (a, e) in enumerate(zip(actual, expected)):
            assert_same(a, e, f'{path}[{index}]')
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9), (path, actual, expected)
    else:
        assert actual == expected, (path, actual, expected)
        assert type(actual) is type(expected), (path, type(actual), type(expected))


@pytest.mark.parametrize('layout_name', ['1-4-1', '7-4-1', '7-4-3'])
def test_description_matches_vissim_record(layout_name):
    with open(VISSIM_NET_DIR_PATH / f'{layout_name}.json', encoding='utf-8') as f:
        expected = json.load(f)

    assert_same(describeNetwork(read_layout(layout_name)), expected)


def test_inpx_reads_queue_settings_and_traffic_side():
    inpx = read_layout('1-4-1')

    assert inpx['traffic_regulation'] == 'RIGHTHANDTRAFFIC'
    assert inpx['queue_settings'] == {
        'begin_speed_kmh': 5.0, 'end_speed_kmh': 10.0, 'max_clear_m': 20.0, 'max_length_m': 500.0,
        'consider_adjacent_lanes': True,
    }


@pytest.mark.parametrize('layout_name, num_controllers', [('1-4-1', 1), ('9-4-1', 9), ('7-4-1-short-branch', 7)])
def test_network_builder_accepts_described_net(monkeypatch, layout_name, num_controllers):
    # Vissim の記録がないレイアウトでも，.inpx から道路網を組み立てられる
    import tests.fakes.vissim_net as vissim_net
    monkeypatch.setattr(vissim_net, 'load_fake_net', lambda name: DescribedNet(describeNetwork(read_layout(name))))
    network = make_network(layout_name, control_method='max_pressure')

    network.buildTopology()

    assert len(network.signal_controllers.getAll()) == num_controllers
    assert all(len(controller.signal_groups.getAll()) == 12 for controller in network.signal_controllers.getAll())
