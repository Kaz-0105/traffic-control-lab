"""流入量と右左折率から，SUMO に入れる車両（出発時刻と経路）を作る（docs/design/sumo-backend.md M3）。

Vissim では，流入（vehicle input）が台/時で車を発生させ，経路決定点（routing decision）を通るたびに
相対流量（RelFlow）で経路を選ぶ。ここでは同じことをエピソードの開始時に乱数で行い，車両ごとに
- 出発時刻（流入ごとのポアソン到着）
- Vissim のリンクの並び（コネクタを含む）と，各経路決定点で選んだ経路とその区間
を決める。SUMO には，リンクの並びを edge の並びに直して <vehicle> で渡す。

経路決定点を通る前の車両に，SUMO が先に知っている経路を見せないように（Q2），
選んだ経路は，その経路の区間（決定点のリンク〜行き先のリンクの手前）にいる間だけ VehRoutSta として返す。
"""
from collections import deque
from dataclasses import dataclass, field
from xml.sax.saxutils import quoteattr

MAX_ROUTE_LINKS = 500  # 経路が回り続けるときの上限


@dataclass
class RouteChoice:
    decision: int
    route: int
    start_index: int  # 経路決定点のリンクの，links の中での位置
    end_index: int  # 行き先のリンクの位置（ここに入ったら経路は終わり）


@dataclass
class PlannedVehicle:
    id: int
    depart: float
    vehicle_type: str
    links: list
    choices: list = field(default_factory=list)
    speed_factor: float = 1.0  # 希望速度 ÷ 車線の速度（.rou.xml の speedFactor）


class VissimGraph:
    """Vissim のリンクとコネクタのつながり"""

    def __init__(self, inpx):
        self.links = {link['no']: link for link in inpx['links']}
        self.successors = {link_no: [] for link_no in self.links}
        for link in inpx['links']:
            if link['from_link'] is not None:
                self.successors[link['from_link']].append(link['no'])
                self.successors[link['no']].append(link['to_link'])
        for successors in self.successors.values():
            successors.sort()
        self.decisions_by_link = {}
        for decision in inpx['routing_decisions']:
            self.decisions_by_link.setdefault(decision['link'], []).append(decision)

    def isConnector(self, link_no):
        return self.links[link_no]['from_link'] is not None

    def path(self, start, dest, link_seq=()):
        """start から dest までのリンクの並び（両端を含む）。link_seq があればそれを通る"""
        if link_seq:
            path = [start, *link_seq, dest]
            for upstream, downstream in zip(path, path[1:]):
                if downstream not in self.successors[upstream]:
                    raise ValueError(f'経路のリンク {upstream} -> {downstream} がつながっていない')
            return path
        previous = {start: None}
        queue = deque([start])
        while queue:
            link_no = queue.popleft()
            if link_no == dest:
                break
            for successor in self.successors[link_no]:
                if successor not in previous:
                    previous[successor] = link_no
                    queue.append(successor)
        if dest not in previous:
            raise ValueError(f'リンク {start} から {dest} への経路がない')
        path = [dest]
        while path[-1] != start:
            path.append(previous[path[-1]])
        return path[::-1]


def sampleRoute(graph, start_link, route_ratios, rng):
    """流入リンクから，経路決定点ごとに経路を選んでリンクの並びを作る。

    route_ratios: {(decision, route): 相対流量}
    """
    links = [start_link]
    choices = []
    current = start_link
    while len(links) < MAX_ROUTE_LINKS:
        decisions = graph.decisions_by_link.get(current, [])
        if len(decisions) > 1:
            raise ValueError(f'リンク {current} に経路決定点が複数ある')
        if decisions:
            decision = decisions[0]
            weights = [route_ratios.get((decision['no'], route['no']), 0.0) for route in decision['routes']]
            total = sum(weights)
            if total <= 0:
                raise ValueError(f'経路決定点 {decision["no"]} の相対流量がすべて 0')
            route = decision['routes'][_choose(rng, weights, total)]
            path = graph.path(current, route['dest_link'], route['link_seq'])
            start_index = len(links) - 1
            links.extend(path[1:])
            choices.append(RouteChoice(decision['no'], route['no'], start_index, len(links) - 1))
            current = route['dest_link']
            # 行き先のリンクから先は，次の経路決定点か網の外まで進む
            successors = graph.successors[current]
            if not successors:
                break
            if len(successors) > 1:
                raise ValueError(f'経路 {decision["no"]}-{route["no"]} の行き先 {current} の先が分かれている')
            current = successors[0]
            links.append(current)
            continue

        successors = graph.successors[current]
        if not successors:
            break
        if len(successors) > 1:
            raise ValueError(f'経路決定点のないリンク {current} の先が分かれている: {successors}')
        current = successors[0]
        links.append(current)
    return links, choices


def _choose(rng, weights, total):
    threshold = rng.random() * total
    cumulative = 0.0
    for index, weight in enumerate(weights):
        cumulative += weight
        if threshold < cumulative:
            return index
    return len(weights) - 1


def planVehicles(inpx, inputs, route_ratios, duration, rng, vehicle_types, vehicle_mix, speed_factor):
    """エピソードの車両を作る。

    inputs: {流入リンク: 台/時}，route_ratios: {(decision, route): 相対流量}
    vehicle_types: 車種の分類（CAR / HGV など）-> SUMO の vType の ID
    vehicle_mix: 車種の割合（config/meta/vehicles.csv。objects/network/speed_plan.py の readVehicleMix の形）
    speed_factor: (下限, 上限)。車両ごとの speedFactor をこの区間の一様分布から引く
    """
    graph = VissimGraph(inpx)
    composition = [(row['category'], row['share']) for row in vehicle_mix if row['category'] in vehicle_types]
    if not composition:
        raise ValueError(f'no vehicle category in {sorted(vehicle_types)} is in the vehicle mix')
    weights = [share for _, share in composition]
    vehicles = []
    for link_no in sorted(inputs):
        volume = inputs[link_no]
        if volume is None or volume <= 0:
            continue
        time = 0.0
        while True:
            time += rng.expovariate(volume / 3600.0)
            if time >= duration:
                break
            links, choices = sampleRoute(graph, link_no, route_ratios, rng)
            category = composition[_choose(rng, weights, sum(weights))][0]
            vehicles.append(PlannedVehicle(0, round(time, 2), vehicle_types[category], links, choices))
    vehicles.sort(key=lambda vehicle: (vehicle.depart, vehicle.links[0]))
    # 到着と経路の乱数の順を変えないよう，speedFactor は全車両を決めたあとに引く
    lower, upper = speed_factor
    for number, vehicle in enumerate(vehicles, start=1):
        vehicle.id = number
        vehicle.speed_factor = lower if lower == upper else rng.uniform(lower, upper)
    return vehicles


def sumoEdges(links, graph, mapping):
    """Vissim のリンクの並び -> SUMO の edge の並び。コネクタは交差点の内部車線なので飛ばす"""
    edges = []
    for index, link_no in enumerate(links):
        if graph.isConnector(link_no):
            continue
        parts = mapping['links'][link_no]['edges']
        start = 0
        end = len(parts) - 1
        if index > 0 and graph.isConnector(links[index - 1]):
            start = parts.index(mapping['connectors'][links[index - 1]]['lanes'][0]['to_edge'])
        if index + 1 < len(links) and graph.isConnector(links[index + 1]):
            end = parts.index(mapping['connectors'][links[index + 1]]['lanes'][0]['from_edge'])
        edges.extend(parts[start:end + 1])
    return edges


def writeRoutes(path, vehicles, graph, mapping, vehicle_type_definitions):
    """<routes> を書く。vehicle_type_definitions: {vType の ID: {属性: 値}}"""
    lines = ['<routes>']
    for type_id, attributes in sorted(vehicle_type_definitions.items()):
        attribute_text = ' '.join(f'{name}={quoteattr(str(value))}' for name, value in attributes.items())
        lines.append(f'    <vType id={quoteattr(type_id)} {attribute_text}/>')
    for vehicle in vehicles:
        edges = ' '.join(sumoEdges(vehicle.links, graph, mapping))
        lines.append(
            f'    <vehicle id="{vehicle.id}" type={quoteattr(vehicle.vehicle_type)} depart="{vehicle.depart:.2f}" '
            f'departLane="best" departSpeed="max" speedFactor="{vehicle.speed_factor:.4f}">'
            f'<route edges={quoteattr(edges)}/></vehicle>'
        )
    lines.append('</routes>')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
