"""tests/helpers/make_single_road_layout.py（今の 9-4-1 を，交差点の間の道路が 1 本の形に直す）のテスト。"""
from pathlib import Path

import pandas as pd
import pytest

from libs.demand import readLayoutTopology
from libs.layout import findLayoutDirPath
from objects.simulator.backends.sumo.inpx_topology import readInpx
from tests.helpers.make_single_road_layout import make_single_road_layout

ROOT_DIR_PATH = Path(__file__).resolve().parents[3]


@pytest.fixture(scope='module', params=['9-4-1', '9-4-1-short-branch'])
def layouts(request, tmp_path_factory):
    source = findLayoutDirPath(ROOT_DIR_PATH / 'layout', request.param)
    output = tmp_path_factory.mktemp('layout') / f'{request.param}-single-road'
    make_single_road_layout(source, output)
    return source, output


def read(layout_dir_path):
    tables = {name: pd.read_csv(layout_dir_path / f'{name}.csv') for name in ('roads', 'road_link_tags', 'intersection_road_tags')}
    return tables, readInpx(layout_dir_path / 'vissim' / 'network.inpx')


def items_on(inpx, name, link_no):
    return [item for item in inpx[name] if item['link'] == link_no]


def test_roads_and_connections(layouts):
    source, output = layouts
    before, after = readLayoutTopology(source), readLayoutTopology(output)
    tables, _ = read(output)

    assert len(before.road_connections) == len(after.road_connections) == 24
    # 残る道路の番号は変わらない。なくなるのは，次の流入道路につながる流出道路だけ
    source_road_ids = set(read(source)[0]['roads']['id'])
    assert set(tables['roads']['id']) == source_road_ids - {output_road for output_road, _ in before.road_connections}
    assert len(tables['roads']) == 48
    assert after.road_connections == sorted((road_id, road_id) for _, road_id in before.road_connections)
    assert after.entry_road_ids == before.entry_road_ids
    assert after.input_road_orders == before.input_road_orders


def test_each_intersection_has_the_same_neighbors(layouts):
    source, output = layouts
    next_road = dict(readLayoutTopology(source).road_connections)
    before, after = read(source)[0]['intersection_road_tags'], read(output)[0]['intersection_road_tags']

    is_output = before['type'] == 'output'
    expected = before['road_id'].where(~is_output, before['road_id'].map(lambda road_id: next_road.get(road_id, road_id)))
    assert after['road_id'].tolist() == expected.tolist()
    pd.testing.assert_frame_equal(after.drop(columns='road_id'), before.drop(columns='road_id'))


def test_no_short_road_and_everything_refers_to_remaining_links(layouts):
    _, output = layouts
    tables, inpx = read(output)
    links = {link['no']: link for link in inpx['links']}

    main_link_ids = tables['road_link_tags'].query("type == 'main'")['link_id']
    assert all(links[link_id]['length'] > 5 for link_id in main_link_ids)
    assert set(tables['road_link_tags']['link_id']) == {no for no, link in links.items() if link['from_link'] is None}

    for link in links.values():
        if link['from_link'] is not None:
            assert 0 <= link['from_pos'] <= links[link['from_link']]['length'] + 0.01
            assert 0 <= link['to_pos'] <= links[link['to_link']]['length'] + 0.01
    for name in ('data_collection_points', 'queue_counters', 'routing_decisions', 'signal_heads'):
        assert all(0 <= item['pos'] <= links[item['link']]['length'] + 0.01 for item in inpx[name])
    point_ids = {point['no'] for point in inpx['data_collection_points']}
    assert all(set(item['points']) <= point_ids for item in inpx['data_collection_measurements'])
    assert len(point_ids) == len(inpx['data_collection_measurements']) == 180 - 24


def test_vehicles_enter_before_the_measurement_points(layouts):
    """交差点から入るコネクターの終わりは，経路決定点・感知器・旅行時間の始まりより手前にある。"""
    source, output = layouts
    tables, inpx = read(output)
    main_link = tables['road_link_tags'].query("type == 'main'").set_index('road_id')['link_id']
    for road_id, _ in readLayoutTopology(output).road_connections:
        link_no = int(main_link[road_id])
        connectors = [link for link in inpx['links'] if link['to_link'] == link_no]
        assert len(connectors) == 3
        positions = [item['pos'] for name in ('data_collection_points', 'routing_decisions') for item in items_on(inpx, name, link_no)]
        positions += [item['start_pos'] for item in inpx['travel_time_measurements'] if item['start_link'] == link_no]
        assert len(positions) == 1 + 1 + 3
        assert max(link['to_pos'] for link in connectors) < min(positions)


def test_positions_on_extended_roads_do_not_move(layouts):
    """道路を伸ばした分だけ位置をずらすので，停止線側から測った分岐の位置は変わらない。"""
    source, output = layouts
    before = {link['no']: link for link in read(source)[1]['links']}
    after = {link['no']: link for link in read(output)[1]['links']}
    for no, link in after.items():
        if link['from_link'] is None:
            continue
        old = before[no]
        assert link['points'] == old['points']
        assert (after[link['from_link']]['length'] - link['from_pos']
                == pytest.approx(before[old['from_link']]['length'] - old['from_pos'], abs=1e-6))


def test_existing_output_is_not_overwritten(layouts):
    source, output = layouts
    with pytest.raises(FileExistsError):
        make_single_road_layout(source, output)
