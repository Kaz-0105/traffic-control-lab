"""Vissim の .inpx（XML）を読み，道路網の記述を作る。

道路網の記述は，NetworkBuilder が初期化で COM から読む値（TOPOLOGY_ATTRIBUTES）と同じ形の dict
（tests/helpers/record_vissim_net.py が Vissim から記録する JSON と同じ形）。
SUMO のときは Vissim を起動できないので，これを described_net.DescribedNet に包んで NetworkBuilder に渡す（D3）。

あわせて，SUMO への変換で使う値（リンクの形，計測点の位置，信号灯器の位置，待ち行列の設定など）も読む（readInpx）。
"""
import math
import xml.etree.ElementTree as ET
from pathlib import Path


def _int(value):
    return None if value is None or value == '' else int(value)


def _float(value):
    return None if value is None or value == '' else float(value)


def _laneRef(value):
    """'10005 1' -> (10005, 1)"""
    link_no, lane_index = value.split()
    return int(link_no), int(lane_index)


def _keys(element, path):
    return [int(ref.get('key')) for ref in element.findall(f'{path}/intObjectRef')]


def _joinNumbers(numbers):
    # COM は複数の要素を指す属性を '1,2' のような文字列で返す
    return ','.join(str(number) for number in numbers)


def polylineLength(points):
    return sum(math.hypot(x2 - x1, y2 - y1) for (x1, y1), (x2, y2) in zip(points, points[1:]))


def readInpx(inpx_path):
    """.inpx を読み，要素ごとの値を dict にまとめる（番号順）。"""
    root = ET.parse(Path(inpx_path)).getroot()

    links = []
    for link in root.findall('links/link'):
        points = [(float(p.get('x')), float(p.get('y'))) for p in link.findall('geometry/linkPolyPts/linkPolyPoint')]
        from_end = link.find('fromLinkEndPt')
        to_end = link.find('toLinkEndPt')
        from_lane = _laneRef(from_end.get('lane')) if from_end is not None else (None, None)
        to_lane = _laneRef(to_end.get('lane')) if to_end is not None else (None, None)
        links.append({
            'no': int(link.get('no')),
            'points': points,
            'length': polylineLength(points),
            'num_lanes': len(link.findall('lanes/lane')),
            'lane_widths': [_float(lane.get('width')) for lane in link.findall('lanes/lane')],
            'from_link': from_lane[0],
            'from_lane': from_lane[1],
            'from_pos': _float(from_end.get('pos')) if from_end is not None else None,
            'to_link': to_lane[0],
            'to_lane': to_lane[1],
            'to_pos': _float(to_end.get('pos')) if to_end is not None else None,
        })

    vehicle_inputs = [
        {
            'no': int(element.get('no')),
            'link': int(element.get('link')),
            'volume': _float(element.find('timeIntVehVols/timeIntervalVehVolume').get('volume')),
            'composition': _int(element.find('timeIntVehVols/timeIntervalVehVolume').get('vehComp')),
        }
        for element in root.findall('vehicleInputs/vehicleInput')
    ]

    # 車種構成: 構成の番号 -> [(車種の分類 CAR / HGV など, 相対流量)]
    vehicle_type_categories = {
        int(element.get('no')): element.get('category') for element in root.findall('vehicleTypes/vehicleType')
    }
    vehicle_compositions = {
        int(element.get('no')): [
            [vehicle_type_categories[int(flow.get('vehType'))], float(flow.get('relFlow'))]
            for flow in element.findall('vehCompRelFlows/vehicleCompositionRelativeFlow')
        ]
        for element in root.findall('vehicleCompositions/vehicleComposition')
    }

    # 希望速度判断と減速区間（docs/design/unify-speed-settings.md。分布はここでは読まず，設定から決める）
    desired_speed_decisions = [
        {
            'no': int(element.get('no')),
            'link': _laneRef(element.get('lane'))[0],
            'vehicle_classes': [
                int(item.get('vehClass')) for item in element.findall('vehClassDesSpeedDistr/vehClassDesSpeedDistribution')
            ],
        }
        for element in root.findall('desSpeedDecisions/desSpeedDecision')
    ]
    reduced_speed_areas = [
        {
            'no': int(element.get('no')),
            'link': _laneRef(element.get('lane'))[0],
            'vehicle_classes': [
                int(item.get('vehClass')) for item in element.findall('vehClassSpeedRed/vehClassSpeedReduction')
            ],
        }
        for element in root.findall('reducedSpeedAreas/reducedSpeedArea')
    ]

    routing_decisions = []
    for decision in root.findall('vehicleRoutingDecisionsStatic/vehicleRoutingDecisionStatic'):
        routes = [
            {
                'no': int(route.get('no')),
                'dest_link': int(route.get('destLink')),
                'dest_pos': _float(route.get('destPos')),
                'link_seq': _keys(route, 'linkSeq'),
            }
            for route in decision.findall('vehRoutSta/vehicleRouteStatic')
        ]
        routing_decisions.append({
            'no': int(decision.get('no')),
            'link': int(decision.get('link')),
            'pos': _float(decision.get('pos')),
            'routes': sorted(routes, key=lambda route: route['no']),
        })

    signal_heads = []
    for head in root.findall('signalHeads/signalHead'):
        link_no, lane_index = _laneRef(head.get('lane'))
        controller_no, group_no = (int(value) for value in head.get('sg').split())
        signal_heads.append({
            'no': int(head.get('no')), 'link': link_no, 'lane': lane_index, 'pos': _float(head.get('pos')),
            'controller': controller_no, 'group': group_no,
        })

    signal_controllers = [
        {
            'no': int(controller.get('no')),
            'groups': sorted(int(group.get('no')) for group in controller.findall('sgs/signalGroup')),
        }
        for controller in root.findall('signalControllers/signalController')
    ]

    queue_counters = [
        {'no': int(element.get('no')), 'link': int(element.get('link')), 'pos': _float(element.get('pos'))}
        for element in root.findall('queueCounters/queueCounter')
    ]

    travel_time_measurements = []
    for element in root.findall('vehicleTravelTimeMeasurements/vehicleTravelTimeMeasurement'):
        start, end = element.find('start'), element.find('end')
        travel_time_measurements.append({
            'no': int(element.get('no')),
            'start_link': int(start.get('link')), 'start_pos': _float(start.get('pos')),
            'end_link': int(end.get('link')), 'end_pos': _float(end.get('pos')),
        })

    delay_measurements = [
        {'no': int(element.get('no')), 'travel_time_measurements': _keys(element, 'vehTravTmMeas')}
        for element in root.findall('delayMeasurements/delayMeasurement')
    ]

    data_collection_points = []
    for element in root.findall('dataCollectionPoints/dataCollectionPoint'):
        link_no, lane_index = _laneRef(element.get('lane'))
        data_collection_points.append({
            'no': int(element.get('no')), 'link': link_no, 'lane': lane_index, 'pos': _float(element.get('pos')),
        })

    data_collection_measurements = [
        {'no': int(element.get('no')), 'points': _keys(element, 'dataCollectionPoints')}
        for element in root.findall('dataCollectionMeasurements/dataCollectionMeasurement')
    ]

    evaluation = root.find('evaluation')
    queue_settings = {
        'begin_speed_kmh': _float(evaluation.get('queueBeginSpeed')),
        'end_speed_kmh': _float(evaluation.get('queueEndSpeed')),
        'max_clear_m': _float(evaluation.get('queueMaxClear')),
        'max_length_m': _float(evaluation.get('queueMaxLength')),
        'consider_adjacent_lanes': evaluation.get('queueConsiderAdjacentLanes') == 'true',
    }

    by_no = lambda items: sorted(items, key=lambda item: item['no'])
    return {
        'traffic_regulation': root.find('netPara').get('trafReg') if root.find('netPara') is not None else None,
        'links': by_no(links),
        'vehicle_inputs': by_no(vehicle_inputs),
        'routing_decisions': by_no(routing_decisions),
        'signal_heads': by_no(signal_heads),
        'signal_controllers': by_no(signal_controllers),
        'queue_counters': by_no(queue_counters),
        'travel_time_measurements': by_no(travel_time_measurements),
        'delay_measurements': by_no(delay_measurements),
        'data_collection_points': by_no(data_collection_points),
        'data_collection_measurements': by_no(data_collection_measurements),
        'queue_settings': queue_settings,
        'vehicle_compositions': vehicle_compositions,
        'desired_speed_decisions': by_no(desired_speed_decisions),
        'reduced_speed_areas': by_no(reduced_speed_areas),
    }


def describeNetwork(inpx):
    """readInpx の結果から，TOPOLOGY_ATTRIBUTES と同じ形の道路網の記述を作る。"""
    return {
        'Links': [
            {
                'No': link['no'],
                'ToLink\\No': link['to_link'],
                'FromLink\\No': link['from_link'],
                'ToLane\\Index': link['to_lane'],
                'FromLane\\Index': link['from_lane'],
                'Length2D': link['length'],
                'ToPos': link['to_pos'],
                'FromPos': link['from_pos'],
                'Lanes': [{'Index': index} for index in range(1, link['num_lanes'] + 1)],
            }
            for link in inpx['links']
        ],
        'VehicleInputs': [{'No': item['no'], 'Link\\No': item['link']} for item in inpx['vehicle_inputs']],
        'VehicleRoutingDecisionsStatic': [
            {
                'No': decision['no'],
                'Link\\No': decision['link'],
                'VehRoutSta': [{'No': route['no'], 'DestLink\\No': route['dest_link']} for route in decision['routes']],
            }
            for decision in inpx['routing_decisions']
        ],
        'SignalHeads': [
            {
                'No': head['no'], 'Lane\\Link\\No': head['link'], 'Lane\\Index': head['lane'],
                'SG\\SC\\No': head['controller'], 'SG\\No': head['group'],
            }
            for head in inpx['signal_heads']
        ],
        'SignalControllers': [
            {'No': controller['no'], 'SGs': [{'No': group} for group in controller['groups']]}
            for controller in inpx['signal_controllers']
        ],
        'QueueCounters': [{'No': item['no'], 'Link\\No': item['link']} for item in inpx['queue_counters']],
        'VehicleTravelTimeMeasurements': [
            {'No': item['no'], 'StartLink\\No': item['start_link'], 'EndLink\\No': item['end_link']}
            for item in inpx['travel_time_measurements']
        ],
        'DelayMeasurements': [
            {'No': item['no'], 'VehTravTmMeas': _joinNumbers(item['travel_time_measurements'])}
            for item in inpx['delay_measurements']
        ],
        'DataCollectionPoints': [
            {'No': item['no'], 'Pos': item['pos'], 'Lane\\Link\\No': item['link'], 'Lane\\Index': item['lane']}
            for item in inpx['data_collection_points']
        ],
        'DataCollectionMeasurements': [
            {'No': item['no'], 'DataCollectionPoints': _joinNumbers(item['points'])}
            for item in inpx['data_collection_measurements']
        ],
    }
