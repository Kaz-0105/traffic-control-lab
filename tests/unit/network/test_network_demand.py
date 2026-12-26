"""Vissim に渡す流入量と右左折率（Network._setParametersToVissim が apply_demand に渡す値）の特性テスト。

レイアウトと流入パターンごとに，(流入の番号, リンクの番号, 台/時) と (経路決定点の番号, 経路の番号, 相対流量) を記録する。
需要の形を変えても（docs/design/layout-demand-split.md），この値が変わらないことを確かめる。
"""
import pytest

from tests.fakes.vissim_net import list_inflow_names, make_network

LAYOUT_NAMES = ['7-4-1', '7-4-3', '1-4-1']


class RecordingAdapter:
    """apply_demand に渡された値だけを覚える。"""

    def __init__(self, adapter):
        self.adapter = adapter
        self.demand = None

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def apply_demand(self, inputs, route_ratios):
        self.demand = (inputs, route_ratios)


def demand_passed_to_vissim(layout_name, inflow_name):
    network = make_network(layout_name, control_method='mpc', inflow_name=inflow_name)
    network.buildTopology()
    recorder = RecordingAdapter(network.vissim.simulator_port)
    network.vissim.simulator_port = recorder
    network._setParametersToVissim()

    inputs, route_ratios = recorder.demand
    vehicle_inputs = {id(vehicle_input.com): vehicle_input for vehicle_input in network.vehicle_inputs.getAll()}
    routes = {
        id(vehicle_route.com): (decision, vehicle_route)
        for decision in network.vehicle_routing_decisions.getAll()
        for vehicle_route in decision.vehicle_routes.getAll()
    }
    return {
        'inputs': [
            [vehicle_inputs[id(handle)].get('id'), vehicle_inputs[id(handle)].link.get('id'), volume]
            for handle, volume in inputs
        ],
        'route_ratios': [
            [routes[id(handle)][0].get('id'), routes[id(handle)][1].get('id'), ratio]
            for handle, ratio in route_ratios
        ],
    }


@pytest.mark.parametrize('layout_name', LAYOUT_NAMES)
def test_demand_passed_to_vissim(layout_name, snapshot):
    demand = {inflow_name: demand_passed_to_vissim(layout_name, inflow_name) for inflow_name in list_inflow_names(layout_name)}

    assert len(demand) >= 4
    snapshot.assert_match(f'demand_{layout_name}', demand)
