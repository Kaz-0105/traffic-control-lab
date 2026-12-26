"""速度の計画を Vissim に書くこと（apply_speed_plan）のテスト（docs/design/unify-speed-settings.md 方針 2）。

COM のメソッド名（AddDesSpeedDistribution など）が正しいかは Vissim でしか確かめられないので，
ここでは偽の COM で「書いた結果」を固定する（docs/todo/lab-verification.md）。
"""
import pytest

from libs.errors import SimulatorError
from objects.network.speed_plan import buildSpeedPlan
from objects.simulator.backends.sumo.inpx_topology import readInpx
from objects.simulator.simulator_port import SPEED_DISTRIBUTION_FIRST_KEY, FakeAdapter, VissimComAdapter
from libs.layout import getVissimFilePathMap
from tests.fakes.vissim_net import make_network


class FakeElement:
    def __init__(self, **attributes):
        self.attributes = dict(attributes)

    def AttValue(self, attribute):
        return self.attributes[attribute]

    def SetAttValue(self, attribute, value):
        self.attributes[attribute] = value


class FakeCollection:
    def __init__(self, elements):
        self.elements = {element.attributes['No']: element for element in elements}

    def GetAll(self):
        return tuple(self.elements.values())

    def ItemByKey(self, key):
        return self.elements[key]

    def ItemKeyExists(self, key):
        return key in self.elements


class FakePoints:
    def __init__(self):
        self.points = []

    def GetAll(self):
        return tuple(self.points)

    def AddSpeedDistributionDataPoint(self, key, x, fx):
        point = FakeElement(No=key, X=x, FX=fx)
        self.points.append(point)
        return point

    def RemoveSpeedDistributionDataPoint(self, point):
        self.points.remove(point)


class FakeDistributions(FakeCollection):
    def AddDesSpeedDistribution(self, key, points):
        distribution = FakeElement(No=key)
        distribution.SpeedDistrDatPts = FakePoints()
        # Vissim は新しい分布に既定の点を置く（その点は消して書き直す）
        distribution.SpeedDistrDatPts.AddSpeedDistributionDataPoint(0, 0.0, 0.0)
        self.elements[key] = distribution
        return distribution


def fake_net(decisions, areas, flows):
    composition = FakeElement(No=1)
    composition.VehCompRelFlows = FakeCollection(flows)

    class Net:
        pass

    net = Net()
    net.DesSpeedDistributions = FakeDistributions([])
    net.DesSpeedDecisions = FakeCollection(decisions)
    net.ReducedSpeedAreas = FakeCollection(areas)
    net.VehicleCompositions = FakeCollection([composition])
    return net


def small_plan():
    return {
        'entry_speed': (58.0, 68.0),
        'road_speeds': {1: (58.0, 68.0)},
        'desired_speed_decisions': {1: {'speed': (58.0, 68.0), 'vehicle_classes': [10, 20]}},
        'reduced_speed_areas': {
            1: {'speed': (20.88, 24.48), 'vehicle_classes': [10]},
            2: {'speed': (20.88, 24.48), 'vehicle_classes': [10]},
            3: {'speed': (25.0, 29.0), 'vehicle_classes': [10]},
        },
        'connector_speeds': {},
        'vehicle_mix': [
            {'category': 'CAR', 'vissim_vehicle_type': 100, 'share': 0.98},
            {'category': 'HGV', 'vissim_vehicle_type': 200, 'share': 0.02},
        ],
    }


def make_small_net():
    return fake_net(
        decisions=[FakeElement(No=1)],
        areas=[FakeElement(No=1), FakeElement(No=2), FakeElement(No=3)],
        flows=[FakeElement(No=1, VehType='100'), FakeElement(No=2, VehType='200')],
    )


def distribution_points(net, key):
    return [(point.attributes['X'], point.attributes['FX']) for point in net.DesSpeedDistributions.ItemByKey(key).SpeedDistrDatPts.points]


def test_vissim_adapter_writes_speed_plan():
    net = make_small_net()

    VissimComAdapter(object()).apply_speed_plan(net, small_plan())

    entry = SPEED_DISTRIBUTION_FIRST_KEY
    decision = net.DesSpeedDecisions.ItemByKey(1).attributes
    assert decision['DesSpeedDistr(10)'] == decision['DesSpeedDistr(20)'] == entry
    assert distribution_points(net, entry) == [(58.0, 0.0), (68.0, 1.0)]

    areas = [net.ReducedSpeedAreas.ItemByKey(no).attributes['DesSpeedDistr(10)'] for no in (1, 2, 3)]
    # 同じ速度の区間は同じ分布を使う（0.1 km/h に丸める）
    assert areas[0] == areas[1] != areas[2]
    assert distribution_points(net, areas[0]) == [(20.9, 0.0), (24.5, 1.0)]
    assert distribution_points(net, areas[2]) == [(25.0, 0.0), (29.0, 1.0)]
    assert len(net.DesSpeedDistributions.elements) == 3

    flows = net.VehicleCompositions.ItemByKey(1).VehCompRelFlows
    assert [(flow.attributes['DesSpeedDistr'], flow.attributes['RelFlow']) for flow in flows.GetAll()] == [
        (entry, 0.98), (entry, 0.02),
    ]


def test_vissim_adapter_rewrites_distributions_in_the_next_episode():
    net = make_small_net()
    adapter = VissimComAdapter(object())
    adapter.apply_speed_plan(net, small_plan())

    plan = small_plan()
    plan['entry_speed'] = (48.0, 58.0)
    plan['desired_speed_decisions'][1]['speed'] = (48.0, 58.0)
    adapter.apply_speed_plan(net, plan)

    assert distribution_points(net, SPEED_DISTRIBUTION_FIRST_KEY) == [(48.0, 0.0), (58.0, 1.0)]
    assert len(net.DesSpeedDistributions.elements) == 3


def test_vissim_adapter_rejects_vehicle_types_not_in_mix():
    net = fake_net([], [], [FakeElement(No=1, VehType='100'), FakeElement(No=2, VehType='300')])
    with pytest.raises(SimulatorError):
        VissimComAdapter(object()).apply_speed_plan(net, small_plan())


def test_network_passes_speed_plan_built_from_layout():
    adapter = FakeAdapter()
    network = make_network('1-4-1', adapter=adapter)
    network.buildTopology()

    network._setParametersToVissim()

    config = network.config
    inpx = readInpx(getVissimFilePathMap(config.get('layout_dir_path'))['inpx'])
    expected = buildSpeedPlan(
        inpx, config.get('roads_df'), config.get('road_link_tags_df'), config.get('traffic_info'), config.get('vehicle_mix'),
    )
    assert adapter.speed_plan == expected
    assert adapter.calls[-1] == ('apply_speed_plan',)
