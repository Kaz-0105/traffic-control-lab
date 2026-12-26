"""交差点の間の道路が 1 本の形の道路網を，NetworkBuilder が読めることのテスト。

道路網は tests/fakes/single_road_net.py（十字路 2 つ）。
"""
import pytest

from objects.network.road_connections import downstream_intersection, next_input_road, upstream_intersection
from tests.fakes.single_road_net import A_TO_B_ROAD_ID, B_TO_A_ROAD_ID, make_single_road_network


@pytest.fixture
def network():
    network = make_single_road_network()
    network.buildTopology()
    return network


def test_road_between_intersections_belongs_to_both(network):
    first, second = network.intersections[1], network.intersections[2]
    assert network.roads.count() == 14

    road = network.roads[A_TO_B_ROAD_ID]
    assert first.output_roads[2] is road and second.input_roads[4] is road
    assert road.input_intersection is first and road.output_intersection is second

    road = network.roads[B_TO_A_ROAD_ID]
    assert second.output_roads[4] is road and first.input_roads[2] is road
    assert road.input_intersection is second and road.output_intersection is first


def test_connections_are_found(network):
    first, second = network.intersections[1], network.intersections[2]
    road = network.roads[A_TO_B_ROAD_ID]
    assert next_input_road(road) is road
    assert downstream_intersection(road) is second
    assert upstream_intersection(road) is first

    inner_road_ids = {A_TO_B_ROAD_ID, B_TO_A_ROAD_ID}
    for intersection in (first, second):
        for road in intersection.output_roads.getAll():
            assert (next_input_road(road) is not None) == (road.get('id') in inner_road_ids)
        for road in intersection.input_roads.getAll():
            assert (upstream_intersection(road) is not None) == (road.get('id') in inner_road_ids)


def test_connectors_and_routes_of_each_intersection(network):
    for intersection in network.intersections.getAll():
        assert intersection.connectors.count() == 12
        for road in intersection.input_roads.getAll():
            routes = road.vehicle_routing_decision.vehicle_routes.getAll()
            assert sorted(route.get('route_id') for route in routes) == [1, 2, 3]


def test_data_collection_point_types(network):
    """先に交差点がある道路の入口の感知器は input，網の外へ出る道路は output。"""
    for road in network.roads.getAll():
        types = {point.get('type') for point in road.data_collection_points.getAll()} - {'intersection'}
        assert types == ({'input'} if road.output_intersection is not None else {'output'})
