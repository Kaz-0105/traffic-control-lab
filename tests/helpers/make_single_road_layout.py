"""今のつながったレイアウトを，交差点の間の道路が 1 本の形に直した**試験用**のレイアウトを作る。

SUMO で 1 本の形を試すためのもの（docs/design/single-road-between-intersections.md の方針 2）。
.inpx を XML のまま書き換えるので，Vissim で開けるかは確かめていない。layout/ には置かず，git 管理外の場所に作る。

    uv run python -m tests.helpers.make_single_road_layout 9-4-1 <出力先のディレクトリ>

交差点 A の流出道路（約 1 m）と，その先のコネクターをなくす:
- 次の流入道路の始まりを，なくした流出道路の始まりまで伸ばす。上にあるものの位置は，伸びた分だけずらす。
- 交差点の中のコネクターを，流出道路の代わりに次の流入道路の同じ位置につなぐ。
- なくした流出道路の上の感知器と希望速度判断は消す（次の流入道路の入口に同じものがある）。
- intersection_road_tags.csv では，A の output の行の道路を次の流入道路にする。残る道路の番号は変えない。
"""
import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from libs.demand import readLayoutTopology
from libs.layout import findLayoutDirPath, getVissimFilePathMap
from objects.simulator.backends.sumo.inpx_topology import polylineLength

ROOT_DIR_PATH = Path(__file__).resolve().parents[2]
LINK_ATTRIBUTES = ('link', 'lane', 'destLink', 'link1', 'link2')


def _linkOf(value):
    # 'リンク' または 'リンク 車線'
    return int(value.split()[0])


def _polyline(link):
    return [(float(point.get('x')), float(point.get('y'))) for point in link.iter('linkPolyPoint')]


def _mergeLinks(root, next_link_map):
    """next_link_map: {なくす流出道路の main のリンク: 次の流入道路の main のリンク}"""
    links_element = root.find('links')
    links = {int(link.get('no')): link for link in links_element}

    joints = {
        no for no, link in links.items()
        if link.find('fromLinkEndPt') is not None and _linkOf(link.find('fromLinkEndPt').get('lane')) in next_link_map
    }
    removed = set(next_link_map) | joints

    # 次の流入道路を伸ばす
    extensions = {}
    for old_no, next_no in next_link_map.items():
        old_link, next_link = links[old_no], links[next_no]
        if len(old_link.find('lanes')) != len(next_link.find('lanes')):
            raise ValueError(f'リンク {old_no} と {next_no} の車線数が違う')
        length = polylineLength(_polyline(next_link))
        next_link.find('geometry/linkPolyPts').insert(0, old_link.find('geometry/linkPolyPts')[0])
        extensions[next_no] = polylineLength(_polyline(next_link)) - length

    for no in removed:
        links_element.remove(links[no])

    # なくしたリンクの上の感知器と希望速度判断を消す
    removed_points = set()
    for path in ('dataCollectionPoints', 'desSpeedDecisions'):
        for element in list(root.find(path)):
            if _linkOf(element.get('lane')) in removed:
                root.find(path).remove(element)
                if path == 'dataCollectionPoints':
                    removed_points.add(element.get('no'))
    for measurement in list(root.find('dataCollectionMeasurements')):
        points = measurement.find('dataCollectionPoints')
        for point in list(points):
            if point.get('key') in removed_points:
                points.remove(point)
        if len(points) == 0:
            root.find('dataCollectionMeasurements').remove(measurement)

    for element in root.iter():
        # 伸ばしたリンクの上の位置をずらす
        reference = element.get('lane') or element.get('link')
        if reference is not None and element.get('pos') is not None and _linkOf(reference) in extensions:
            element.set('pos', repr(float(element.get('pos')) + extensions[_linkOf(reference)]))
    for end in links_element.iter('toLinkEndPt'):
        # 交差点の中のコネクターを次の流入道路につなぐ。始まりが同じなので位置はそのまま
        link_no, lane = end.get('lane').split()
        if int(link_no) in next_link_map:
            end.set('lane', f'{next_link_map[int(link_no)]} {lane}')

    _checkReferences(root, removed)


def _checkReferences(root, removed):
    for element in root.iter():
        for name in LINK_ATTRIBUTES:
            value = element.get(name)
            if value and value.split()[0].isdigit() and _linkOf(value) in removed:
                raise ValueError(f'{element.tag} の {name} がなくしたリンク {value} を指している')
    for sequence in root.iter('linkSeq'):
        if any(int(item.get('key')) in removed for item in sequence):
            raise ValueError('経路の linkSeq がなくしたリンクを通っている')


def make_single_road_layout(source_dir_path, output_dir_path):
    source_dir_path, output_dir_path = Path(source_dir_path), Path(output_dir_path)
    if output_dir_path.exists():
        raise FileExistsError(output_dir_path)
    next_road_map = dict(readLayoutTopology(source_dir_path).road_connections)
    if not next_road_map or any(road_id == next_id for road_id, next_id in next_road_map.items()):
        raise ValueError(f'{source_dir_path.name} には，2 本に分かれた交差点の間の道路がない')

    def read(name):
        return pd.read_csv(source_dir_path / f'{name}.csv', index_col=False)

    roads, road_link_tags, road_tags = read('roads'), read('road_link_tags'), read('intersection_road_tags')
    main_link = road_link_tags[road_link_tags['type'] == 'main'].set_index('road_id')['link_id']
    tree = ET.parse(getVissimFilePathMap(source_dir_path)['inpx'])
    _mergeLinks(tree.getroot(), {int(main_link[road_id]): int(main_link[next_id]) for road_id, next_id in next_road_map.items()})

    shutil.copytree(source_dir_path, output_dir_path, ignore=shutil.ignore_patterns('vissim'))
    inpx_path = getVissimFilePathMap(output_dir_path)['inpx']
    inpx_path.parent.mkdir()
    tree.write(inpx_path, encoding='UTF-8', xml_declaration=True)

    is_output = road_tags['type'] == 'output'
    road_tags.loc[is_output, 'road_id'] = road_tags.loc[is_output, 'road_id'].replace(next_road_map)
    tables = {
        'roads': roads[~roads['id'].isin(next_road_map)],
        'road_link_tags': road_link_tags[~road_link_tags['road_id'].isin(next_road_map)],
        'intersection_road_tags': road_tags,
    }
    for name, table in tables.items():
        table.to_csv(output_dir_path / f'{name}.csv', index=False, encoding='utf-8-sig')
    return output_dir_path


def main():
    parser = argparse.ArgumentParser(description='交差点の間の道路を 1 本にした試験用のレイアウトを作る')
    parser.add_argument('layout', help='レイアウト名（例: 9-4-1）')
    parser.add_argument('output', type=Path, help='出力先のディレクトリ（まだないもの。最後の名前がレイアウト名になる）')
    args = parser.parse_args()
    print(make_single_road_layout(findLayoutDirPath(ROOT_DIR_PATH / 'layout', args.layout), args.output))


if __name__ == '__main__':
    main()
