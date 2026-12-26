"""流入量と右左折率から車両を作る処理のテスト（SUMO なし）。"""
import random

import pytest

from objects.simulator.backends.sumo.demand import VissimGraph, planVehicles, sampleRoute, sumoEdges, writeRoutes
from tests.unit.backends.test_sumo_conversion import load

VEHICLE_TYPES = {'CAR': 'car', 'HGV': 'hgv'}
MIX = [
    {'category': 'CAR', 'vissim_vehicle_type': 100, 'share': 0.98},
    {'category': 'HGV', 'vissim_vehicle_type': 200, 'share': 0.02},
]
SPEED_FACTOR = (58 / 60, 68 / 60)


@pytest.fixture(scope='module')
def single():
    inpx, _, mapping = load('1-4-1')
    return inpx, mapping, VissimGraph(inpx)


def test_route_through_branch_follows_link_sequence(single):
    _, _, graph = single

    # 経路決定 1 の経路 3 は，コネクタ 10002 と分岐のリンク 11 を通って 10006 へ
    assert graph.path(5, 10006, [10002, 11]) == [5, 10002, 11, 10006]
    assert graph.path(5, 10005) == [5, 10005]


def test_sample_route_records_choice_span(single):
    _, _, graph = single
    ratios = {(1, 1): 0.0, (1, 2): 0.0, (1, 3): 1.0}

    links, choices = sampleRoute(graph, 5, ratios, random.Random(0))

    assert links[:4] == [5, 10002, 11, 10006]
    assert len(links) == 5 and not graph.successors[links[-1]]  # 行き先の先の流出リンクで網の外へ
    assert [(c.decision, c.route, c.start_index, c.end_index) for c in choices] == [(1, 3, 0, 3)]


def test_route_ratios_are_followed(single):
    inpx, _, _ = single
    ratios = {(d, r): {1: 3.0, 2: 1.0, 3: 1.0}[r] for d in range(1, 5) for r in range(1, 4)}

    vehicles = planVehicles(inpx, {5: 3600.0}, ratios, 3600, random.Random(1), VEHICLE_TYPES, MIX, SPEED_FACTOR)
    routes = [vehicle.choices[0].route for vehicle in vehicles]

    assert 3300 < len(vehicles) < 3900
    assert routes.count(1) / len(routes) == pytest.approx(0.6, abs=0.04)
    assert [vehicle.id for vehicle in vehicles] == list(range(1, len(vehicles) + 1))
    assert all(a.depart <= b.depart for a, b in zip(vehicles, vehicles[1:]))


def test_same_seed_gives_same_vehicles(single):
    inpx, _, _ = single
    ratios = {(1, r): 1.0 for r in range(1, 4)}

    first = planVehicles(inpx, {5: 800.0}, ratios, 300, random.Random(7), VEHICLE_TYPES, MIX, SPEED_FACTOR)
    second = planVehicles(inpx, {5: 800.0}, ratios, 300, random.Random(7), VEHICLE_TYPES, MIX, SPEED_FACTOR)

    assert [(v.depart, v.links, v.vehicle_type) for v in first] == [(v.depart, v.links, v.vehicle_type) for v in second]


def test_sumo_edges_cut_split_link_at_branch(single):
    _, mapping, graph = single

    assert sumoEdges([5, 10002, 11, 10006, 3], graph, mapping) == ['5[0]', '11', '3']
    assert sumoEdges([5, 10005, 2], graph, mapping) == ['5[0]', '5[1]', '2']


def test_write_routes(tmp_path, single):
    inpx, mapping, graph = single
    vehicles = planVehicles(inpx, {5: 800.0}, {(1, 2): 1.0}, 60, random.Random(3), VEHICLE_TYPES, MIX, SPEED_FACTOR)

    path = tmp_path / 'routes.rou.xml'
    writeRoutes(path, vehicles, graph, mapping, {'car': {'length': 4.5}, 'hgv': {'length': 10.0}})
    text = path.read_text(encoding='utf-8')

    assert '<vType id="car" length="4.5"/>' in text
    assert text.count('<vehicle ') == len(vehicles) > 0
    # speedFactor は車両ごと（vType には書かない）
    assert text.count('speedFactor=') == len(vehicles)
    assert f'speedFactor="{vehicles[0].speed_factor:.4f}"' in text


def test_vehicle_mix_is_followed(single):
    inpx, _, _ = single
    mix = [dict(MIX[0], share=0.5), dict(MIX[1], share=0.5)]

    vehicles = planVehicles(inpx, {5: 3600.0}, {(1, 1): 1.0}, 3600, random.Random(1), VEHICLE_TYPES, mix, SPEED_FACTOR)
    types = [vehicle.vehicle_type for vehicle in vehicles]

    assert types.count('hgv') / len(types) == pytest.approx(0.5, abs=0.04)


def test_speed_factor_is_uniform_in_range(single):
    inpx, _, _ = single

    vehicles = planVehicles(inpx, {5: 3600.0}, {(1, 1): 1.0}, 3600, random.Random(1), VEHICLE_TYPES, MIX, SPEED_FACTOR)
    factors = [vehicle.speed_factor for vehicle in vehicles]

    assert all(SPEED_FACTOR[0] <= factor <= SPEED_FACTOR[1] for factor in factors)
    assert sum(factors) / len(factors) == pytest.approx(63 / 60, abs=0.005)


def test_speed_factor_does_not_change_arrivals_and_routes(single):
    inpx, _, _ = single
    ratios = {(1, r): 1.0 for r in range(1, 4)}

    narrow = planVehicles(inpx, {5: 800.0}, ratios, 300, random.Random(7), VEHICLE_TYPES, MIX, (1.0, 1.0))
    wide = planVehicles(inpx, {5: 800.0}, ratios, 300, random.Random(7), VEHICLE_TYPES, MIX, SPEED_FACTOR)

    assert [(v.depart, v.links, v.vehicle_type) for v in narrow] == [(v.depart, v.links, v.vehicle_type) for v in wide]
    assert {v.speed_factor for v in narrow} == {1.0}
