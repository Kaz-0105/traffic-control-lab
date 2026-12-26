from libs.container import Container
from libs.object import Object
from objects.controllers.max_pressure.max_pressure import (
    Vehicle,
    count_movable_vehicles,
    count_route_vehicles,
    downstream_load,
    has_entry_space,
    movement_of_signal_group,
    output_road_order,
    phase_pressures,
    select_phase,
)
from objects.network.road_connections import next_input_road


class MaxPressureControllers(Container):
    def __init__(self, network):
        super().__init__()

        self.config = network.config
        self.executor = network.executor
        self.network = network

        self._initElements()
        return

    def _initElements(self):
        for intersection_id, intersection in self.network.intersections.items(sorted_flg=True):
            self.add(MaxPressureController(self, intersection, intersection_id))
        return

    def update(self):
        for max_pressure_controller in self.getAll():
            max_pressure_controller.update()
        return


class MaxPressureController(Object):
    """交差点 1 つの Max-Pressure 制御器。

    signal_controller に残っているフェーズがなくなったら（decision_steps ごとに），
    圧力が最大のフェーズを選んで decision_steps ステップ分を渡す。
    計算は objects/controllers/max_pressure/max_pressure.py の関数で行う。

    pressure_type:
        standard: Varaiya (2013) のとおり，進路ごとの全車両から圧力を求める
        movable: フェーズごとに，青にしたら動ける車だけを上流の車両として数える
    """
    COUNT_TYPES = ('all', 'queue')
    PRESSURE_TYPES = ('standard', 'movable')

    def __init__(self, max_pressure_controllers, intersection, id):
        super().__init__()

        self.config = max_pressure_controllers.config
        self.executor = max_pressure_controllers.executor
        self.max_pressure_controllers = max_pressure_controllers
        self.network = max_pressure_controllers.network

        self._initProps(id)
        self._connectObjects(intersection)
        return

    def _initProps(self, id):
        self.id = id

        max_pressure_info = self.config.get('max_pressure_info')
        self.decision_steps = max_pressure_info['decision_steps']
        self.count_type = max_pressure_info['count_type']
        if self.count_type not in self.COUNT_TYPES:
            raise NotImplementedError(f"Not supported count_type: {self.count_type}")
        # pressure_type がなかったころの設定は standard と同じ
        self.pressure_type = max_pressure_info.get('pressure_type', 'standard')
        if self.pressure_type not in self.PRESSURE_TYPES:
            raise NotImplementedError(f"Not supported pressure_type: {self.pressure_type}")
        if self.pressure_type == 'movable':
            self.vehicle_gap = max_pressure_info['vehicle_gap']
        self.num_phases_map = max_pressure_info['phases']

        # 直近の判断で求めた圧力（確認・デバッグ用）。movable では移動の圧力がフェーズごとに違うので，movement_pressure_map は None
        self.movement_pressure_map = None
        self.phase_pressure_map = None
        return

    def _connectObjects(self, intersection):
        # set intersection and signal_controller
        self.intersection = intersection
        self.intersection.max_pressure_controller = self
        self.signal_controller = self.intersection.signal_controller
        self.signal_controller.max_pressure_controller = self

        # set roads
        self.num_roads = self.intersection.get('num_roads')
        self.input_roads = self.intersection.input_roads
        self.output_roads = self.intersection.output_roads

        # set phase_map (use phases whose id <= num_phases, the same as MPC)
        num_phases = self.num_phases_map[f"{self.num_roads}-road"]
        self.phase_map = {
            phase_id: signal_group_ids
            for phase_id, signal_group_ids in self.signal_controller.get('phase_map').items()
            if phase_id <= num_phases
        }
        return

    def _getRouteIds(self, road):
        vehicles_df = road.get('vehicles_df')
        if self.count_type == 'queue':
            vehicles_df = vehicles_df[vehicles_df['in_queue'].astype(bool)]
        return [int(route_id) for route_id in vehicles_df['route_id']]

    def _getRouteCounts(self, road):
        return count_route_vehicles(self._getRouteIds(road), road.get('turn_ratios'))

    def _getDownstreamLoad(self, output_road):
        # 網の外へ出る道路は詰まらないとみなす
        downstream_road = next_input_road(output_road)
        if downstream_road is None:
            return 0.0

        # 下流の車両 = 次の交差点の流入道路にいる車両 + 流出道路にいる車両。
        # 流出道路の車両は次の進路がまだ決まっていないので，route_id 0 として先の道路の右左折率で按分する
        # （交差点の間の道路が 1 本の形では，流出道路と流入道路が同じ道路なので 1 回だけ数える）
        route_ids = self._getRouteIds(downstream_road)
        if output_road is not downstream_road:
            route_ids = route_ids + [0] * len(self._getRouteIds(output_road))
        turn_ratios = downstream_road.get('turn_ratios')
        return downstream_load(count_route_vehicles(route_ids, turn_ratios), turn_ratios)

    def _updatePressures(self):
        downstream_load_map = {
            order_id: self._getDownstreamLoad(output_road)
            for order_id, output_road in self.output_roads.items()
        }

        if self.pressure_type == 'movable':
            self.phase_pressure_map = self._getMovablePhasePressures(downstream_load_map)
            return

        self.movement_pressure_map = {}
        for input_order_id, input_road in self.input_roads.items():
            for route_id, upstream_count in self._getRouteCounts(input_road).items():
                output_order_id = output_road_order(input_order_id, route_id, self.num_roads)
                self.movement_pressure_map[(input_order_id, route_id)] = upstream_count - downstream_load_map[output_order_id]

        self.phase_pressure_map = phase_pressures(self.phase_map, self.movement_pressure_map, self.num_roads)
        return

    def _getMovablePhasePressures(self, downstream_load_map):
        input_road_vehicles = {order_id: self._getInputRoadVehicles(road) for order_id, road in self.input_roads.items()}
        open_order_ids = {order_id for order_id, road in self.output_roads.items() if self._hasEntrySpace(road)}

        pressures = {}
        for phase_id, signal_group_ids in self.phase_map.items():
            movements = {movement_of_signal_group(signal_group_id, self.num_roads) for signal_group_id in signal_group_ids}
            pressure = 0.0
            for input_order_id, input_road in self.input_roads.items():
                output_order_ids = {
                    route_id: output_road_order(input_order_id, route_id, self.num_roads)
                    for order_id, route_id in movements if order_id == input_order_id
                }
                if len(output_order_ids) == 0:
                    continue

                # 青でも，流出道路の入口に空きがない進路は進めない
                movable_routes = {route_id for route_id, order_id in output_order_ids.items() if order_id in open_order_ids}
                counts = count_movable_vehicles(
                    **input_road_vehicles[input_order_id], movable_routes=movable_routes,
                    turn_ratios=input_road.get('turn_ratios'), vehicle_gap=self.vehicle_gap,
                )
                pressure += sum(counts[route_id] - downstream_load_map[order_id] for route_id, order_id in output_order_ids.items())
            pressures[phase_id] = pressure
        return pressures

    def _getInputRoadVehicles(self, road):
        """count_movable_vehicles に渡す，流入道路の車の並びと道路の寸法。"""
        vehicles_df = road.get('vehicles_df').sort_values(by='position', ascending=False)
        main_link = road.get('main_link')
        right_connector = road.get('right_connector')

        main_lanes = {lane_id: [] for lane_id in main_link.lanes.getKeys()}
        branch_vehicles = []
        for link_id, lane_id, route_id, position, length, in_queue in zip(
            vehicles_df['link_id'], vehicles_df['lane_id'], vehicles_df['route_id'],
            vehicles_df['position'], vehicles_df['length'], vehicles_df['in_queue'],
        ):
            counted = self.count_type == 'all' or bool(in_queue)
            vehicle = Vehicle(int(route_id), float(position), float(length), counted)
            if link_id == main_link.get('id'):
                main_lanes[lane_id].append(vehicle)
            else:
                branch_vehicles.append(vehicle)

        has_branch = right_connector is not None
        return {
            'main_lanes': list(main_lanes.values()),
            'branch_vehicles': branch_vehicles,
            'main_length': main_link.get('length'),
            'branch_position': right_connector.get('from_pos') if has_branch else None,
            'connector_length': right_connector.get('length') if has_branch else 0.0,
            'right_lane_length': road.get('right_link').get('length') if has_branch else 0.0,
        }

    def _hasEntrySpace(self, output_road):
        # 網の外へ出る道路は詰まらないとみなす
        downstream_road = next_input_road(output_road)
        if downstream_road is None:
            return True

        # 2 本に分かれた形では流出道路はごく短く，車は先の交差点の流入道路にたまるので，両方の入口を見る
        roads = [output_road] if output_road is downstream_road else [output_road, downstream_road]
        return all(has_entry_space(self._getMainLaneTails(road), self.vehicle_gap) for road in roads)

    def _getMainLaneTails(self, road):
        """has_entry_space に渡す，本線の車線ごとの車の (position, length, in_queue)。"""
        main_link = road.get('main_link')
        lanes = {lane_id: [] for lane_id in main_link.lanes.getKeys()}
        vehicles_df = road.get('vehicles_df')
        for link_id, lane_id, position, length, in_queue in zip(
            vehicles_df['link_id'], vehicles_df['lane_id'], vehicles_df['position'],
            vehicles_df['length'], vehicles_df['in_queue'],
        ):
            if link_id == main_link.get('id'):
                lanes[lane_id].append((float(position), float(length), bool(in_queue)))
        return list(lanes.values())

    def update(self):
        # 前に決めたフェーズが残っている間は何もしない
        if self.signal_controller.get('remaining_steps') > 0:
            return

        self._updatePressures()
        phase_id = select_phase(self.phase_pressure_map, self.signal_controller.get('current_phase_id'))
        self.signal_controller.setPhases([phase_id] * self.decision_steps)
        return
