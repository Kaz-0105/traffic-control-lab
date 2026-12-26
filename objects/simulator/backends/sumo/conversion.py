"""Vissim の .inpx を SUMO の道路網に変換し，Vissim の番号との対応表を作る（docs/design/sumo-backend.md 4.3）。

1. .inpx のハッシュ・SUMO の版・変換オプションからキャッシュの場所を決める。あれば使う。
2. netconvert の --vissim-file で 1 回目の変換をし，信号灯器のある進路が通る交差点を信号交差点にする。
3. その交差点を --tls.set に渡して 2 回目の変換をする。
4. リンク・コネクタ・信号グループと SUMO の edge・connection・(tl, linkIndex) の対応表を作る。
   対応しないもの・重複するものがあれば止める。
5. 同時に青になる進路同士を request.foes で検査する。
6. 道路網の記述・対応表・変換の記録を保存する。

単独でも動かせる:
    uv run --group sumo python -m objects.simulator.backends.sumo.conversion            # 全レイアウト
    uv run --group sumo python -m objects.simulator.backends.sumo.conversion 1-4-1 7-4-1

SUMO の道路網の読み取り（parseSumoNet）以降は SUMO なしで動くので，単体テストでは
tests/fixtures/sumo/ に置いた変換結果を使う。
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from objects.simulator.backends.sumo.inpx_topology import describeNetwork, readInpx

CONVERSION_FORMAT_VERSION = 3
NETCONVERT_OPTIONS = ('--no-turnarounds', 'true')
SPLIT_EDGE_PATTERN = re.compile(r'^(\d+)\[(\d+)\]$')
# 信号灯器のない進路の色（信号の制御を受けず，優先関係に従う）
UNSIGNALLED_STATE = 'O'


class ConversionError(Exception):
    """変換・対応表・検査で止めるべき問題。メッセージに対象の番号を書く。"""


# ----------------------------------------------------------------------
# SUMO の実行ファイル
# ----------------------------------------------------------------------
def sumoHome():
    """SUMO_HOME。環境変数がなければ pip の eclipse-sumo の場所。"""
    if os.environ.get('SUMO_HOME'):
        return Path(os.environ['SUMO_HOME'])
    try:
        import sumo
    except ImportError as error:
        raise ConversionError('SUMO が見つからない。`uv sync --group sumo` で入れるか，SUMO_HOME を設定する') from error
    return Path(sumo.SUMO_HOME)


def sumoBinary(name):
    home_bin = sumoHome() / 'bin'
    for candidate in (home_bin / f'{name}.exe', home_bin / name):
        if candidate.exists():
            return str(candidate)
    found = shutil.which(name)
    if found is None:
        raise ConversionError(f'{name} が見つからない（SUMO_HOME={sumoHome()}）')
    return found


def sumoEnvironment():
    return {**os.environ, 'SUMO_HOME': str(sumoHome())}


def sumoVersion():
    result = subprocess.run(
        [sumoBinary('netconvert'), '--version'], capture_output=True, text=True, check=True, env=sumoEnvironment(),
    )
    match = re.search(r'Version (\S+)', result.stdout)
    return match.group(1) if match else result.stdout.splitlines()[0]


def runNetconvert(inpx_path, output_path, tls_junctions=()):
    command = [sumoBinary('netconvert'), '--vissim-file', str(inpx_path), '-o', str(output_path), *NETCONVERT_OPTIONS]
    if tls_junctions:
        command += ['--tls.set', ','.join(tls_junctions)]
    result = subprocess.run(command, capture_output=True, text=True, env=sumoEnvironment())
    if result.returncode != 0:
        raise ConversionError(f'netconvert failed for {inpx_path}:\n{result.stderr}')
    return result.stderr


# ----------------------------------------------------------------------
# SUMO の道路網の読み取り
# ----------------------------------------------------------------------
def parseSumoNet(net_path):
    """.net.xml から，対応表と検査に使う値だけを読む。"""
    root = ET.parse(Path(net_path)).getroot()
    edges = {}
    lanes = {}
    for edge in root.findall('edge'):
        edge_lanes = []
        for lane in edge.findall('lane'):
            lanes[lane.get('id')] = {
                'edge': edge.get('id'),
                'index': int(lane.get('index')),
                'length': float(lane.get('length')),
                'speed': float(lane.get('speed')),
            }
            edge_lanes.append(lane.get('id'))
        edges[edge.get('id')] = {
            'function': edge.get('function', 'normal'),
            'from': edge.get('from'),
            'to': edge.get('to'),
            'lanes': edge_lanes,
        }

    connections = []
    for connection in root.findall('connection'):
        if connection.get('from').startswith(':'):
            continue
        connections.append({
            'from': connection.get('from'),
            'to': connection.get('to'),
            'from_lane': int(connection.get('fromLane')),
            'to_lane': int(connection.get('toLane')),
            'via': connection.get('via'),
            'tl': connection.get('tl'),
            'link_index': int(connection.get('linkIndex')) if connection.get('linkIndex') is not None else None,
        })

    # 内部車線のつながり（:1_7_0 -> :1_12_0 のように途中で分かれた内部車線をたどる）
    internal_next = {}
    for connection in root.findall('connection'):
        if connection.get('from').startswith(':') and connection.get('via'):
            from_lane = f"{connection.get('from')}_{connection.get('fromLane')}"
            internal_next[from_lane] = connection.get('via')

    junctions = {}
    for junction in root.findall('junction'):
        if junction.get('type') == 'internal':
            continue
        junctions[junction.get('id')] = {
            'type': junction.get('type'),
            'requests': {
                int(request.get('index')): request.get('foes')
                for request in junction.findall('request')
            },
            'responses': {
                int(request.get('index')): request.get('response')
                for request in junction.findall('request')
            },
        }

    tl_logics = {logic.get('id'): len(logic.find('phase').get('state')) for logic in root.findall('tlLogic')}
    return {
        'edges': edges, 'lanes': lanes, 'connections': connections, 'internal_next': internal_next,
        'junctions': junctions, 'tl_logics': tl_logics,
    }


def edgeLink(edge_id):
    """SUMO の edge の ID から，元の Vissim のリンクの番号と区間の番号。'1[1]' -> (1, 1)，'9' -> (9, 0)"""
    match = SPLIT_EDGE_PATTERN.match(edge_id)
    if match:
        return int(match.group(1)), int(match.group(2))
    if edge_id.isdigit():
        return int(edge_id), 0
    return None, None


def viaChain(sumo_net, via):
    """connection の via から始まる内部車線の並び（途中で分かれていれば後ろまで）"""
    chain = []
    lane = via
    while lane is not None and lane not in chain:
        chain.append(lane)
        lane = sumo_net['internal_next'].get(lane)
    return chain


def junctionOfVia(via):
    # 内部車線 ':<junction>_<index>_<lane>'
    return via[1:].rsplit('_', 2)[0]


def requestIndexOfVia(via):
    return int(via[1:].rsplit('_', 2)[1])


# ----------------------------------------------------------------------
# 対応表
# ----------------------------------------------------------------------
def _linkEdges(inpx, sumo_net):
    """Vissim のリンク（コネクタ以外）-> SUMO の edge の並び（上流から）"""
    link_edges = {}
    for edge_id, edge in sumo_net['edges'].items():
        if edge['function'] != 'normal':
            continue
        link_no, part = edgeLink(edge_id)
        if link_no is None:
            raise ConversionError(f'SUMO の edge {edge_id} が Vissim のリンクに対応しない')
        link_edges.setdefault(link_no, []).append((part, edge_id))

    result = {}
    for link in inpx['links']:
        if link['from_link'] is not None:
            continue  # コネクタは edge にならない（交差点の内部車線になる）
        if link['no'] not in link_edges:
            raise ConversionError(f'Vissim のリンク {link["no"]} が SUMO の edge にない')
        result[link['no']] = [edge_id for _, edge_id in sorted(link_edges.pop(link['no']))]
    if link_edges:
        raise ConversionError(f'Vissim にないリンクの edge がある: {sorted(link_edges)}')
    return result


def _connectionsBetween(sumo_net, from_edges, to_edges):
    from_set, to_set = set(from_edges), set(to_edges)
    return [c for c in sumo_net['connections'] if c['from'] in from_set and c['to'] in to_set]


def buildMapping(inpx, sumo_net):
    """Vissim の番号 <-> SUMO の ID の対応表を作る。対応しない・重複するものがあれば ConversionError。"""
    links_by_no = {link['no']: link for link in inpx['links']}
    link_edges = _linkEdges(inpx, sumo_net)

    links = {}
    for link_no, edge_ids in link_edges.items():
        link = links_by_no[link_no]
        for edge_id in edge_ids:
            num_sumo_lanes = len(sumo_net['edges'][edge_id]['lanes'])
            if num_sumo_lanes != link['num_lanes']:
                raise ConversionError(
                    f'リンク {link_no} の車線数が違う: Vissim {link["num_lanes"]}, SUMO {edge_id} {num_sumo_lanes}'
                )
        # 分割された区間の間の内部車線（車線ごと）
        joints = []
        for upstream, downstream in zip(edge_ids, edge_ids[1:]):
            joint = {}
            for connection in _connectionsBetween(sumo_net, [upstream], [downstream]):
                joint[connection['from_lane']] = viaChain(sumo_net, connection['via']) if connection['via'] else []
            joints.append(joint)
        links[link_no] = {'edges': edge_ids, 'joints': joints, 'length': link['length'], 'num_lanes': link['num_lanes']}

    connectors = {}
    used_connections = set()
    for link in inpx['links']:
        if link['from_link'] is None:
            continue
        from_edges = link_edges.get(link['from_link'])
        to_edges = link_edges.get(link['to_link'])
        if from_edges is None or to_edges is None:
            raise ConversionError(f'コネクタ {link["no"]} の両端のリンク {link["from_link"]} / {link["to_link"]} が SUMO にない')
        candidates = _connectionsBetween(sumo_net, from_edges, to_edges)
        lanes = []
        for offset in range(link['num_lanes']):
            from_lane = link['from_lane'] - 1 + offset
            to_lane = link['to_lane'] - 1 + offset
            matched = [c for c in candidates if c['from_lane'] == from_lane and c['to_lane'] == to_lane]
            if len(matched) != 1:
                raise ConversionError(
                    f'コネクタ {link["no"]} の車線 {offset + 1}（{link["from_link"]}-{link["from_lane"] + offset} -> '
                    f'{link["to_link"]}-{link["to_lane"] + offset}）に対応する SUMO の connection が {len(matched)} 個'
                )
            connection = matched[0]
            key = (connection['from'], connection['from_lane'], connection['to'], connection['to_lane'])
            if key in used_connections:
                raise ConversionError(f'SUMO の connection {key} が複数のコネクタに対応する')
            used_connections.add(key)
            lanes.append({
                'from_edge': connection['from'], 'from_lane': connection['from_lane'],
                'to_edge': connection['to'], 'to_lane': connection['to_lane'],
                'via': viaChain(sumo_net, connection['via']) if connection['via'] else [],
                'tl': connection['tl'], 'link_index': connection['link_index'],
            })
        connectors[link['no']] = {
            'from_link': link['from_link'], 'to_link': link['to_link'], 'length': link['length'], 'lanes': lanes,
        }

    used_lanes = set()
    for link in links.values():
        for edge_id in link['edges']:
            used_lanes.update(sumo_net['edges'][edge_id]['lanes'])
        for joint in link['joints']:
            for chain in joint.values():
                used_lanes.update(chain)
    for connector in connectors.values():
        for lane in connector['lanes']:
            used_lanes.update(lane['via'])
    lane_lengths = {lane_id: sumo_net['lanes'][lane_id]['length'] for lane_id in sorted(used_lanes)}

    normal_lane_speed = max(
        sumo_net['lanes'][lane_id]['speed'] for link in links.values() for edge_id in link['edges']
        for lane_id in sumo_net['edges'][edge_id]['lanes']
    )
    return {
        'links': links, 'connectors': connectors, 'lane_lengths': lane_lengths, 'normal_lane_speed': normal_lane_speed,
    }


def findSignalJunctions(inpx, sumo_net, link_edges=None):
    """信号制御器 -> SUMO の交差点。信号灯器のあるコネクタが通る交差点を，制御器ごとに 1 つに決める。"""
    if link_edges is None:
        link_edges = _linkEdges(inpx, sumo_net)
    links_by_no = {link['no']: link for link in inpx['links']}
    controller_junctions = {}
    for head in inpx['signal_heads']:
        connector = links_by_no.get(head['link'])
        if connector is None or connector['from_link'] is None:
            raise ConversionError(f'信号灯器 {head["no"]} がコネクタ上にない（リンク {head["link"]}）')
        for connection in _connectionsBetween(sumo_net, link_edges[connector['from_link']], link_edges[connector['to_link']]):
            if connection['via']:
                controller_junctions.setdefault(head['controller'], set()).add(junctionOfVia(connection['via']))

    result = {}
    owners = {}
    for controller_no, junctions in sorted(controller_junctions.items()):
        if len(junctions) != 1:
            raise ConversionError(f'信号制御器 {controller_no} の進路が複数の交差点にまたがる: {sorted(junctions)}')
        junction = junctions.pop()
        if junction in owners:
            raise ConversionError(f'交差点 {junction} に信号制御器 {owners[junction]} と {controller_no} が対応する')
        owners[junction] = controller_no
        result[controller_no] = junction
    return result


def buildSignalMapping(inpx, mapping, controller_junctions, sumo_net):
    """信号制御器 -> {tl, num_links, groups: {group: [linkIndex]}, unsignalled: [linkIndex]}"""
    signals = {}
    for controller in inpx['signal_controllers']:
        controller_no = controller['no']
        if controller_no not in controller_junctions:
            raise ConversionError(f'信号制御器 {controller_no} に信号灯器がない')
        tl = controller_junctions[controller_no]
        if tl not in sumo_net['tl_logics']:
            raise ConversionError(f'信号制御器 {controller_no} の交差点 {tl} が SUMO の信号になっていない')
        groups = {group: [] for group in controller['groups']}
        for head in inpx['signal_heads']:
            if head['controller'] != controller_no:
                continue
            connector = mapping['connectors'][head['link']]
            lane = connector['lanes'][head['lane'] - 1]
            if lane['tl'] != tl or lane['link_index'] is None:
                raise ConversionError(f'信号灯器 {head["no"]} の進路が交差点 {tl} の信号に入っていない')
            groups[head['group']].append(lane['link_index'])

        owners = {}
        for group, indices in groups.items():
            if not indices:
                raise ConversionError(f'信号制御器 {controller_no} のグループ {group} に進路がない')
            for index in indices:
                if index in owners and owners[index] != group:
                    raise ConversionError(
                        f'交差点 {tl} の linkIndex {index} がグループ {owners[index]} と {group} に入っている'
                    )
                owners[index] = group
        num_links = sumo_net['tl_logics'][tl]
        # linkIndex -> 交差点の request の番号（青のときに譲る相手を調べる）
        request_of = {}
        for connector in mapping['connectors'].values():
            for lane in connector['lanes']:
                if lane['tl'] == tl and lane['via']:
                    request_of[lane['link_index']] = requestIndexOfVia(lane['via'][0])
        responses = sumo_net['junctions'][tl]['responses']
        # 青で譲る相手（linkIndex の list）。相手も青なら 'g'（譲る青）にする
        yields_to = {}
        for index, request in request_of.items():
            response = responses[request]
            yields_to[index] = sorted(
                other for other, other_request in request_of.items() if response[len(response) - 1 - other_request] == '1'
            )
        signals[controller_no] = {
            'yields_to': yields_to,
            'tl': tl,
            'num_links': num_links,
            'groups': {group: sorted(set(indices)) for group, indices in groups.items()},
            'unsignalled': [index for index in range(num_links) if index not in owners],
        }
    return signals


# ----------------------------------------------------------------------
# 現示の競合の検査
# ----------------------------------------------------------------------
def phaseGroups(phases_df):
    """phases_<n>.csv -> {phase id: {グループ番号}}（有効な現示だけ）"""
    columns = [column for column in phases_df.columns if column.startswith('signal_group')]
    result = {}
    for _, row in phases_df.iterrows():
        if 'active_flg' in row and int(row['active_flg']) != 1:
            continue
        result[int(row['id'])] = {int(row[column]) for column in columns if pd.notna(row[column])}
    return result


def findPhaseConflicts(signals, mapping, sumo_net, phases):
    """同時に青になる進路同士が SUMO の交差点で競合する（request.foes）組を返す。"""
    via_of_link_index = {}
    for connector in mapping['connectors'].values():
        for lane in connector['lanes']:
            if lane['tl'] is not None and lane['via']:
                via_of_link_index[(lane['tl'], lane['link_index'])] = lane['via'][0]

    conflicts = []
    for controller_no, signal in sorted(signals.items()):
        tl = signal['tl']
        requests = sumo_net['junctions'][tl]['requests']
        for phase_id, green_groups in sorted(phases.items()):
            green = sorted(
                index for group in green_groups if group in signal['groups'] for index in signal['groups'][group]
            )
            requests_of = {index: requestIndexOfVia(via_of_link_index[(tl, index)]) for index in green}
            for i, first in enumerate(green):
                for second in green[i + 1:]:
                    foes = requests[requests_of[first]]
                    if foes[len(foes) - 1 - requests_of[second]] == '1':
                        conflicts.append({
                            'controller': controller_no, 'tl': tl, 'phase': phase_id,
                            'link_indices': (first, second),
                        })
    return conflicts


# ----------------------------------------------------------------------
# 変換とキャッシュ
# ----------------------------------------------------------------------
def cacheKey(inpx_path, sumo_version):
    digest = hashlib.sha256()
    digest.update(Path(inpx_path).read_bytes())
    digest.update(sumo_version.encode())
    digest.update(' '.join(NETCONVERT_OPTIONS).encode())
    digest.update(str(CONVERSION_FORMAT_VERSION).encode())
    return digest.hexdigest()[:16]


def _phasesOf(root_dir_path, num_roads):
    path = Path(root_dir_path) / 'config' / 'meta' / 'phases' / f'phases_{num_roads}.csv'
    return phaseGroups(pd.read_csv(path, index_col=False))


def convertLayout(layout_dir_path, cache_root, root_dir_path, force=False):
    """レイアウトを変換して，成果物のパスと記録を返す。キャッシュがあればそれを使う。

    返す dict: net（.net.xml）, description（道路網の記述），mapping（対応表），record（変換の記録）
    """
    from libs.layout import getVissimFilePathMap

    layout_dir_path = Path(layout_dir_path)
    inpx_path = getVissimFilePathMap(layout_dir_path)['inpx']
    version = sumoVersion()
    cache_dir_path = Path(cache_root) / layout_dir_path.name / cacheKey(inpx_path, version)
    record_path = cache_dir_path / 'record.json'
    if record_path.exists() and not force:
        return loadConversion(cache_dir_path)

    inpx = readInpx(inpx_path)
    cache_dir_path.mkdir(parents=True, exist_ok=True)
    first_path = cache_dir_path / 'first.net.xml'
    net_path = cache_dir_path / 'network.net.xml'

    first_warnings = runNetconvert(inpx_path, first_path)
    first_net = parseSumoNet(first_path)
    controller_junctions = findSignalJunctions(inpx, first_net)
    warnings = runNetconvert(inpx_path, net_path, tls_junctions=sorted(set(controller_junctions.values())))
    first_path.unlink()

    sumo_net = parseSumoNet(net_path)
    mapping = buildMapping(inpx, sumo_net)
    # 2 回目の変換で交差点の ID が変わっていないことを確かめる
    if findSignalJunctions(inpx, sumo_net) != controller_junctions:
        raise ConversionError(f'{layout_dir_path.name}: 2 回目の変換で信号交差点が変わった')
    mapping['signals'] = buildSignalMapping(inpx, mapping, controller_junctions, sumo_net)

    # 現示の表は道路数で選ぶ（1 本の道路に左折・直進・右折の 3 グループ）
    conflicts = []
    for controller_no, signal in sorted(mapping['signals'].items()):
        phases = _phasesOf(root_dir_path, len(signal['groups']) // 3)
        conflicts += findPhaseConflicts({controller_no: signal}, mapping, sumo_net, phases)

    description = describeNetwork(inpx)
    record = {
        'layout': layout_dir_path.name,
        'sumo_version': version,
        'netconvert_options': list(NETCONVERT_OPTIONS),
        'inpx_sha256_16': cacheKey(inpx_path, version),
        'format_version': CONVERSION_FORMAT_VERSION,
        'traffic_regulation': inpx['traffic_regulation'],
        'num_signal_controllers': len(mapping['signals']),
        'num_signal_links': sum(
            len(indices) for signal in mapping['signals'].values() for indices in signal['groups'].values()
        ),
        'num_unsignalled_links': sum(len(signal['unsignalled']) for signal in mapping['signals'].values()),
        'phase_conflicts': conflicts,
        'netconvert_warnings': [line for line in (first_warnings + warnings).splitlines() if line.startswith('Warning')],
    }
    _writeJson(cache_dir_path / 'description.json', description)
    _writeJson(cache_dir_path / 'mapping.json', mapping)
    _writeJson(cache_dir_path / 'inpx.json', inpx)
    _writeJson(record_path, record)
    return loadConversion(cache_dir_path)


def _writeJson(path, value):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=1)
        f.write('\n')


def _intKeys(value):
    """JSON で文字列になった番号のキーを int に戻す（tl の ID などの文字列はそのまま）"""
    if isinstance(value, dict):
        return {(int(key) if isinstance(key, str) and key.isdigit() else key): _intKeys(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_intKeys(item) for item in value]
    return value


def loadConversion(cache_dir_path):
    cache_dir_path = Path(cache_dir_path)

    def read(name):
        with open(cache_dir_path / name, encoding='utf-8') as f:
            return json.load(f)

    return {
        'dir': cache_dir_path,
        'net': cache_dir_path / 'network.net.xml',
        'description': read('description.json'),
        'mapping': _intKeys(read('mapping.json')),
        'inpx': _intKeys(read('inpx.json')),
        'record': read('record.json'),
    }


def main(argv=None):
    from libs.layout import LAYOUT_MARKER_FILE_NAME, findLayoutDirPath

    parser = argparse.ArgumentParser(description='Vissim のレイアウトを SUMO に変換して検査する')
    parser.add_argument('layouts', nargs='*', help='レイアウト名（省略時は layout/legacy 以外の全レイアウト）')
    parser.add_argument('--cache-dir', default='data/sumo_cache')
    parser.add_argument('--force', action='store_true', help='キャッシュがあっても変換し直す')
    args = parser.parse_args(argv)

    root_dir_path = Path(__file__).resolve().parents[4]
    layout_root = root_dir_path / 'layout'
    if args.layouts:
        layout_dir_paths = [findLayoutDirPath(layout_root, name) for name in args.layouts]
    else:
        layout_dir_paths = sorted(
            path.parent for path in layout_root.rglob(LAYOUT_MARKER_FILE_NAME) if 'legacy' not in path.parts
        )

    failed = 0
    total_controllers = total_links = 0
    for layout_dir_path in layout_dir_paths:
        try:
            result = convertLayout(layout_dir_path, root_dir_path / args.cache_dir, root_dir_path, force=args.force)
        except ConversionError as error:
            failed += 1
            print(f'NG  {layout_dir_path.name}: {error}')
            continue
        record = result['record']
        total_controllers += record['num_signal_controllers']
        total_links += record['num_signal_links']
        conflict_phases = sorted({(c['controller'], c['phase']) for c in record['phase_conflicts']})
        status = 'OK ' if not conflict_phases else 'CONFLICT'
        print(
            f'{status} {layout_dir_path.name}: 信号 {record["num_signal_controllers"]}, '
            f'進路 {record["num_signal_links"]}, 信号なし {record["num_unsignalled_links"]}, '
            f'競合のある (制御器, 現示) {len(conflict_phases)}'
        )
        if conflict_phases:
            failed += 1
    print(f'合計: 信号 {total_controllers}, 進路 {total_links}, 失敗・競合 {failed} / {len(layout_dir_paths)}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
