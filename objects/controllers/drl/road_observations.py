"""道路 1 本分の観測（DRL の状態量の道路・車線・車両の特徴量）を作る。

- `RoadObserver`: 流入道路。`LocalAgent` が自分の流入道路の状態量を作るのに使う。
- `ExitRoadObserver`: 網の外へ出る流出道路（出口）。
- `DownstreamRoad`: 交差点の流出方向 1 つ分の下流の道路。内側なら次の交差点の流入道路，
  出口なら流出道路そのものを観測し，出口フラグを足す（docs/design/downstream-state.md）。

読むのは道路・リンク・車線の属性と `road.get('vehicles_df')` だけで，Vissim の COM は呼ばない。
報酬用の待ち判定（`wait_flg`）は `LocalAgent` に残している。
"""
import pandas as pd
import torch

from libs.common import Common
from objects.network.road_connections import next_input_road

# 正規化の基準
MAX_DELAY = 120  # s
REFERENCE_INFLOW_RATE = 0.5  # veh/(s*lane)

# 車両データの列（加工後）
VEHICLE_COLUMNS = ['id', 'position_1', 'position_2', 'length', 'speed', 'lane_id', 'link_id', 'route_id', 'wait_link_id', 'wait_lane_id']

def downstreamEnabled(drl_info):
    """状態量に下流の道路を入れるか（`drl.observation.downstream.enabled`）。設定がない古い設定ファイルは入れない。"""
    return bool(drl_info['state'].get('downstream', {}).get('enabled', False))


LANE_TYPE_FEATURES = {
    'left': [1, 0, 0],
    'main': [0, 1, 0],
    'right': [0, 0, 1],
}


class RoadObserver(Common):
    """流入道路 1 本の観測を作る。

    length_info_map: {link_id: {'length', 'start_pos', 'signal_pos'}}
        start_pos は道路の入口からリンクの始まりまでの距離，signal_pos は道路の入口からそのリンクの停止線までの距離。
    branch_pos: 右左折車線が本線から分かれる位置（分岐がなければ None）
    lanes_map: {車線の順番: Lane}。右折車線 → 本線 → 左折車線の順に 1 から番号を付ける。
    """

    def __init__(self, road):
        super().__init__()
        self.road = road
        self._initLengthInfoMap()
        self._initLanesMap()
        return

    def _initLengthInfoMap(self):
        self.length_info_map = {}
        self.branch_pos = None
        for link in self.road.links.getAll():
            if link.get('type') == 'main':
                self.length_info_map[link.get('id')] = {
                    'length': link.get('length'),
                    'start_pos': 0,
                    'signal_pos': link.get('length'),
                }
            elif link.get('type') == 'connector':
                self.length_info_map[link.get('id')] = {
                    'length': link.get('length'),
                    'start_pos': link.get('from_pos'),
                    'signal_pos': link.get('from_pos') + link.get('length') - link.get('to_pos') + link.to_link.get('length'),
                }
                self.branch_pos = link.get('from_pos')
            elif link.get('type') in ['right', 'left']:
                from_connector_info = {
                    'from_pos': 0,
                    'length': 0,
                    'to_pos': 0,
                }
                for connector in link.from_links.getAll():
                    from_connector_info['from_pos'] += connector.get('from_pos')
                    from_connector_info['length'] += connector.get('length')
                    from_connector_info['to_pos'] += connector.get('to_pos')

                for length_key in from_connector_info.keys():
                    from_connector_info[length_key] /= len(link.from_links.getAll())

                start_pos = from_connector_info['from_pos'] + from_connector_info['length'] - from_connector_info['to_pos']
                self.length_info_map[link.get('id')] = {
                    'length': link.get('length'),
                    'start_pos': start_pos,
                    'signal_pos': start_pos + link.get('length'),
                }
            else:
                raise NotImplementedError(f"Not supported link type: {link.get('type')}")
        return

    def _initLanesMap(self):
        self.lanes_map = {}
        counter = 1
        for link_type in ['right', 'main', 'left']:
            for link in self.road.links.getAll():
                if link.get('type') != link_type:
                    continue

                for lane_id in link.lanes.getKeys(sorted_flg=True):
                    self.lanes_map[counter] = link.lanes[lane_id]
                    counter += 1
        return

    def makeVehiclesDf(self):
        """道路の車両データに，入口からの位置（position_1）・待つ車線（wait_link_id, wait_lane_id）・停止線までの距離（position_2）を足す。

        進路の決まっていない車（route_id = 0）は除く。停止線に近い順に並べる。
        """
        vehicles_df = self.road.get('vehicles_df').copy()
        if vehicles_df.shape[0] == 0:
            return pd.DataFrame(columns=VEHICLE_COLUMNS)

        vehicles_df = vehicles_df.drop(columns=['in_queue', 'road_id'])

        # position_1: 道路の入口からの距離
        vehicles_df['position_1'] = [
            vehicle_row['position'] + self.length_info_map[int(vehicle_row['link_id'])]['start_pos']
            for _, vehicle_row in vehicles_df.iterrows()
        ]
        vehicles_df = vehicles_df.sort_values(by='position_1', ascending=False)
        vehicles_df = vehicles_df.reset_index(drop=True)
        vehicles_df = vehicles_df.drop(columns=['position'])

        # 進路の決まっていない車（route_id = 0, next_link_id = nan）を除く
        vehicles_df = vehicles_df[~(vehicles_df['route_id'].astype(int) == 0)].copy().reset_index(drop=True)

        # wait_link_id, wait_lane_id: 停止線で待つリンクと車線
        wait_link_id_list = []
        wait_lane_id_list = []
        for _, vehicle_row in vehicles_df.iterrows():
            if int(vehicle_row['next_link_id']) not in self.road.links.getKeys():
                wait_link_id_list.append(int(vehicle_row['link_id']))
                wait_lane_id_list.append(int(vehicle_row['lane_id']))
                continue

            next_link = self.road.links[int(vehicle_row['next_link_id'])]
            if next_link.get('type') == 'connector':
                wait_link = next_link.to_link
                wait_lane = next_link.to_lane
            elif next_link.get('type') in ['right', 'left']:
                wait_link = next_link
                wait_lane = self.road.links[int(vehicle_row['link_id'])].to_lane
            else:
                raise NotImplementedError(f"Not supported link type: {next_link.get('type')}")

            wait_link_id_list.append(int(wait_link.get('id')))
            wait_lane_id_list.append(int(wait_lane.get('id')))

        vehicles_df['wait_link_id'] = wait_link_id_list
        vehicles_df['wait_lane_id'] = wait_lane_id_list
        vehicles_df = vehicles_df.drop(columns=['next_link_id'])

        # position_2: 停止線までの距離
        vehicles_df['position_2'] = [
            self.length_info_map[int(vehicle_row['wait_link_id'])]['signal_pos'] - vehicle_row['position_1']
            for _, vehicle_row in vehicles_df.iterrows()
        ]
        return vehicles_df

    def splitByLane(self, vehicles_df):
        """{車線の順番: その車線の車両データ}。右左折車線には，その車線へ入る connector 上の車も含める。"""
        lane_vehicles_df_map = {}
        for lane_order_id, lane in self.lanes_map.items():
            on_lane = (vehicles_df['link_id'] == lane.link.get('id')) & (vehicles_df['lane_id'] == lane.get('id'))
            if lane.link.get('type') in ['left', 'right']:
                on_lane = on_lane | (vehicles_df['link_id'] == lane.from_connector.get('id'))

            lane_vehicles_df_map[lane_order_id] = vehicles_df[on_lane].copy().reset_index(drop=True)
        return lane_vehicles_df_map

    def makeRoadFeatures(self):
        """[列長 / 道路長，平均遅れ / MAX_DELAY，流入率 / 基準流入率，右左折率（合計 1）]"""
        road = self.road
        road_features = [
            road.get('max_queue_length') / road.get('length'),
            road.get('average_delay') / MAX_DELAY,
            road.get('inflow_rate') / (REFERENCE_INFLOW_RATE * road.main_link.lanes.count()),
        ]
        turn_ratio_list = list(road.get('turn_ratios').values())
        road_features.extend([turn_ratio / sum(turn_ratio_list) for turn_ratio in turn_ratio_list])
        return road_features

    def makeLaneFeatures(self, lane, spacing, max_length):
        """[台数 / 詰まったときの台数，車線長 / 最長の道路長，車線の種類（左・本線・右の one-hot）]"""
        lane_type = lane.link.get('type')
        if lane_type not in LANE_TYPE_FEATURES:
            raise NotImplementedError(f"Not supported lane type: {lane_type}")

        return [
            lane.get('num_vehicles') / (lane.get('length') / spacing),
            lane.get('length') / max_length,
            *LANE_TYPE_FEATURES[lane_type],
        ]

    def makeVehicleFeatures(self, vehicles_df, num_roads, num_vehicles):
        """停止線に近い順に num_vehicles 台。1 台は [行き先の one-hot（num_roads），停止線までの距離 / 停止線の位置，速度 / 制限速度，存在]。

        足りない分は 0 で埋める。
        """
        vehicle_features_list = []
        for vehicle_id, vehicle_row in vehicles_df.iterrows():
            if vehicle_id >= num_vehicles:
                break

            vehicle_features = self._makeRouteFeatures(int(vehicle_row['route_id']), num_roads)
            vehicle_features.extend([
                vehicle_row['position_2'] / self.length_info_map[int(vehicle_row['wait_link_id'])]['signal_pos'],
                vehicle_row['speed'] / self.road.get('max_speed'),
                1,
            ])
            vehicle_features_list.append(vehicle_features)

        if len(vehicle_features_list) < num_vehicles:
            vehicle_features_list.extend([[0] * (num_roads + 3)] * (num_vehicles - len(vehicle_features_list)))
        return vehicle_features_list

    def _makeRouteFeatures(self, route_id, num_roads):
        route_features = [0] * num_roads
        route_features[route_id] = 1
        return route_features

    def makeRoadState(self, lane_vehicles_df_map, num_roads, num_vehicles, spacing, max_length):
        """`state['roads'][f"road_{k}"]` と同じ形: {'road': tensor, 'lanes': {'lane_j': {'lane': tensor, 'vehicles': tensor}}}"""
        road_state = {
            'road': torch.tensor(self.makeRoadFeatures(), dtype=torch.float32),
            'lanes': {},
        }
        for lane_order_id, lane in self.lanes_map.items():
            road_state['lanes'][f"lane_{lane_order_id}"] = {
                'lane': torch.tensor(self.makeLaneFeatures(lane, spacing, max_length), dtype=torch.float32),
                'vehicles': torch.tensor(
                    self.makeVehicleFeatures(lane_vehicles_df_map[lane_order_id], num_roads, num_vehicles),
                    dtype=torch.float32,
                ),
            }
        return road_state


class ExitRoadObserver(RoadObserver):
    """網の外へ出る流出道路（出口）。分岐のない本線だけの道路を想定する。

    信号がないので，「停止線」の代わりに道路の終わりを使う。車両は進路が決まっていないので除かず，
    行き先の特徴量は 0 にする。
    """

    def __init__(self, road, num_roads):
        self.num_roads = num_roads
        super().__init__(road)
        return

    def _initLengthInfoMap(self):
        self.length_info_map = {}
        self.branch_pos = None
        for link in self.road.links.getAll():
            if link.get('type') != 'main':
                raise NotImplementedError(f"Not supported link type for exit road: {link.get('type')}")

            self.length_info_map[link.get('id')] = {
                'length': link.get('length'),
                'start_pos': 0,
                'signal_pos': link.get('length'),
            }
        return

    def makeVehiclesDf(self):
        """道路の車両データに，入口からの位置（position_1）・道路の終わりまでの距離（position_2）を足す。道路の終わりに近い順。"""
        vehicles_df = self.road.get('vehicles_df').copy()
        if vehicles_df.shape[0] == 0:
            return pd.DataFrame(columns=VEHICLE_COLUMNS)

        vehicles_df['position_1'] = [
            vehicle_row['position'] + self.length_info_map[int(vehicle_row['link_id'])]['start_pos']
            for _, vehicle_row in vehicles_df.iterrows()
        ]
        vehicles_df = vehicles_df.sort_values(by='position_1', ascending=False).reset_index(drop=True)
        vehicles_df['wait_link_id'] = vehicles_df['link_id'].astype(int)
        vehicles_df['wait_lane_id'] = vehicles_df['lane_id'].astype(int)
        vehicles_df['position_2'] = [
            self.length_info_map[int(vehicle_row['wait_link_id'])]['signal_pos'] - vehicle_row['position_1']
            for _, vehicle_row in vehicles_df.iterrows()
        ]
        return vehicles_df[VEHICLE_COLUMNS]

    def makeRoadFeatures(self):
        """[列長 0，平均遅れ / MAX_DELAY，流入率 / 基準流入率，右左折率 0]

        出口には列長の計測器がなく，流入率は道路の入口のデータ収集点（type が output）で測る。
        """
        road = self.road
        inflow_rate = 0.0
        for data_collection_point in road.data_collection_points.getAll():
            if data_collection_point.get('type') == 'output':
                inflow_rate = data_collection_point.get('flow_rate')
                break

        return [
            0.0,
            road.get('average_delay') / MAX_DELAY,
            inflow_rate / (REFERENCE_INFLOW_RATE * road.main_link.lanes.count()),
            *([0] * (self.num_roads - 1)),
        ]

    def _makeRouteFeatures(self, route_id, num_roads):
        return [0] * num_roads


class DownstreamRoad(Common):
    """交差点の流出方向 1 つ分の下流の道路。

    output_road: 交差点の流出道路。先に交差点があれば（内側），その交差点の流入道路を観測する
        （交差点の間の道路が 1 本の形では，output_road 自身）。
        なければ（出口），流出道路そのものを観測する。
    reference_observer: 同じ方向の自分の流入道路の観測。下流の車線をこの車線の並びにそろえる。
        内側は車線数が同じでなければならない。出口は本線の車線を reference の本線の位置に入れ，残りを 0 で埋める。
    """

    def __init__(self, output_road, reference_observer, num_roads):
        super().__init__()
        self.output_road = output_road

        downstream_road = next_input_road(output_road)
        if downstream_road is None:
            self.exit_flg = 1
            self.observer = ExitRoadObserver(output_road, num_roads)
            self._initExitLaneOrderMap(reference_observer)
        else:
            self.exit_flg = 0
            next_num_roads = downstream_road.get('output_intersection').get('num_roads')
            if next_num_roads != num_roads:
                raise NotImplementedError(
                    f"Downstream road {downstream_road.get('id')} enters an intersection with {next_num_roads} roads, "
                    f"but this intersection has {num_roads} roads."
                )
            self.observer = RoadObserver(downstream_road)
            self._initInnerLaneOrderMap(reference_observer)
        return

    def _initInnerLaneOrderMap(self, reference_observer):
        num_lanes = len(self.observer.lanes_map)
        num_reference_lanes = len(reference_observer.lanes_map)
        if num_lanes != num_reference_lanes:
            raise NotImplementedError(
                f"Downstream road {self.observer.road.get('id')} has {num_lanes} lanes, "
                f"but the input road in the same direction has {num_reference_lanes} lanes."
            )

        # {状態量の車線の順番: 観測する道路の車線の順番}
        self.lane_order_map = {lane_order_id: lane_order_id for lane_order_id in reference_observer.lanes_map.keys()}
        return

    def _initExitLaneOrderMap(self, reference_observer):
        reference_main_order_ids = [
            lane_order_id for lane_order_id, lane in reference_observer.lanes_map.items()
            if lane.link.get('type') == 'main'
        ]
        exit_order_ids = list(self.observer.lanes_map.keys())
        if len(exit_order_ids) > len(reference_main_order_ids):
            raise NotImplementedError(
                f"Exit road {self.output_road.get('id')} has {len(exit_order_ids)} lanes, "
                f"but the input road in the same direction has {len(reference_main_order_ids)} main lanes."
            )

        self.lane_order_map = {lane_order_id: None for lane_order_id in reference_observer.lanes_map.keys()}
        for reference_order_id, exit_order_id in zip(reference_main_order_ids, exit_order_ids):
            self.lane_order_map[reference_order_id] = exit_order_id
        return

    def makeState(self, num_roads, num_vehicles, spacing, max_length):
        """`state['downstream_roads'][f"road_{k}"]`: 流入道路と同じ形で，道路の特徴量の最後に出口フラグを足したもの。"""
        observer = self.observer
        lane_vehicles_df_map = observer.splitByLane(observer.makeVehiclesDf())
        road_state = observer.makeRoadState(lane_vehicles_df_map, num_roads, num_vehicles, spacing, max_length)

        num_lane_features = 2 + len(LANE_TYPE_FEATURES['main'])
        lanes_state = {}
        for lane_order_id, observed_order_id in self.lane_order_map.items():
            if observed_order_id is None:
                lanes_state[f"lane_{lane_order_id}"] = {
                    'lane': torch.zeros(num_lane_features, dtype=torch.float32),
                    'vehicles': torch.zeros(num_vehicles, num_roads + 3, dtype=torch.float32),
                }
            else:
                lanes_state[f"lane_{lane_order_id}"] = road_state['lanes'][f"lane_{observed_order_id}"]

        return {
            'road': torch.cat([road_state['road'], torch.tensor([self.exit_flg], dtype=torch.float32)]),
            'lanes': lanes_state,
        }
