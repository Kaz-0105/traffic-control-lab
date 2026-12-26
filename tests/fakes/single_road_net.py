"""交差点の間の道路が 1 本の形の，小さな道路網（十字路 2 つ）。

記録した 1-4-1 の道路網（tests/fixtures/vissim_net/1-4-1.json）を 2 つ並べ，A の流出道路を B の流入道路に，
B の流出道路を A の流入道路にまとめて作る（docs/design/single-road-between-intersections.md）。

    交差点 1（A）: 1-4-1 のまま。交差点 2（B）: 道路は +10，リンクと計測器は +100
    A → B: 道路 11（A の流出 order 2，B の流入 order 4）。A の流出道路 2 はなくなる
    B → A: 道路 4（B の流出 order 4，A の流入 order 2）。B の流出道路 13 はなくなる
"""
import json

import pandas as pd

from tests.fakes.vissim_com import FakeCom
from tests.fakes.vissim_net import VISSIM_NET_DIR_PATH, FakeComList, _com, make_network

ROAD_OFFSET = 10
NO_OFFSET = 100

A_TO_B_ROAD_ID = 11
B_TO_A_ROAD_ID = 4
MERGED_ROAD_MAP = {2: A_TO_B_ROAD_ID, 13: B_TO_A_ROAD_ID}  # なくなる流出道路 -> まとめた先の流入道路
MERGED_LINK_MAP = {2: 101, 103: 4}  # 同じことを本線のリンクで書いたもの

LINK_KEYS = ('Link\\No', 'Lane\\Link\\No')
# 交差点 B でずらさない番号（車線の番号，信号グループの番号，位置）
FIXED_KEYS = ('ToLane\\Index', 'FromLane\\Index', 'Lane\\Index', 'Index', 'SG\\No', 'Length2D', 'ToPos', 'FromPos', 'Pos')


def _shift(info):
    """交差点 B の要素。番号をずらす（信号制御器だけは 1 -> 2）。"""
    shifted = {}
    for key, value in info.items():
        if key == 'SGs' or key in FIXED_KEYS or value is None:
            shifted[key] = value
        elif isinstance(value, list):
            shifted[key] = [_shift(child) for child in value]
        elif key == 'SG\\SC\\No':
            shifted[key] = value + 1
        elif isinstance(value, str):  # '1,2' のような番号の並び
            shifted[key] = ','.join(str(int(number) + NO_OFFSET) for number in value.split(','))
        else:
            shifted[key] = value + NO_OFFSET
    return shifted


def make_single_road_net_info():
    net_info = json.loads((VISSIM_NET_DIR_PATH / '1-4-1.json').read_text(encoding='utf-8'))
    merged = {name: elements + [_shift(element) for element in elements] for name, elements in net_info.items()}
    merged['SignalControllers'] = net_info['SignalControllers'] + [{**net_info['SignalControllers'][0], 'No': 2}]

    # まとめて消えるリンクと，その上の計測器。交差点の中のコネクターは次の流入道路につなぐ
    merged['Links'] = [
        {**link, 'ToLink\\No': MERGED_LINK_MAP.get(link['ToLink\\No'], link['ToLink\\No'])}
        for link in merged['Links'] if link['No'] not in MERGED_LINK_MAP
    ]
    removed_points = {
        str(point['No']) for point in merged['DataCollectionPoints'] if point['Lane\\Link\\No'] in MERGED_LINK_MAP
    }
    for name in ('QueueCounters', 'DataCollectionPoints'):
        merged[name] = [
            element for element in merged[name]
            if not any(element.get(key) in MERGED_LINK_MAP for key in LINK_KEYS)
        ]
    merged['DataCollectionMeasurements'] = [
        element for element in merged['DataCollectionMeasurements'] if element['DataCollectionPoints'] not in removed_points
    ]

    # 車が網に入るのは外周の流入道路だけ
    entry_links = set(MERGED_LINK_MAP.values())
    merged['VehicleInputs'] = [element for element in merged['VehicleInputs'] if element['Link\\No'] not in entry_links]
    return merged


def _duplicate(df, **offsets):
    second = df.copy()
    for column, offset in offsets.items():
        second[column] += offset
    return pd.concat([df, second], ignore_index=True)


def make_single_road_network(control_method='mpc'):
    """道路網を作る前の Network。`network.buildTopology()` で道路網を作る。"""
    network = make_network('1-4-1', control_method=control_method)
    config = network.config

    roads_df = _duplicate(config.get('roads_df'), id=ROAD_OFFSET)
    config.set('roads_df', roads_df[~roads_df['id'].isin(MERGED_ROAD_MAP)])
    link_tags_df = _duplicate(config.get('road_link_tags_df'), road_id=ROAD_OFFSET, link_id=NO_OFFSET)
    config.set('road_link_tags_df', link_tags_df[~link_tags_df['road_id'].isin(MERGED_ROAD_MAP)])
    config.set('intersections_df', _duplicate(config.get('intersections_df'), id=1))
    # 交差点の間の道路は，手前の交差点の output と先の交差点の input の 2 行で書く
    tags_df = _duplicate(config.get('intersection_road_tags_df'), intersection_id=1, road_id=ROAD_OFFSET)
    tags_df['road_id'] = tags_df['road_id'].replace(MERGED_ROAD_MAP)
    config.set('intersection_road_tags_df', tags_df)

    inflow_volume_map = config.get('inflow_volume_map')
    config.set('inflow_volume_map', {
        road_id + offset: volume for offset in (0, ROAD_OFFSET) for road_id, volume in inflow_volume_map.items()
        if road_id + offset not in MERGED_ROAD_MAP.values()
    })
    template_map = config.get('turn_ratio_template_map')
    config.set('turn_ratio_template_map', {
        (intersection_id + offset, order_id): template_id
        for offset in (0, 1) for (intersection_id, order_id), template_id in template_map.items()
    })

    network.com = FakeCom(**{
        name: FakeComList(_com(element) for element in elements)
        for name, elements in make_single_road_net_info().items()
    })
    network.vissim.simulator_port.network = network.com
    return network
