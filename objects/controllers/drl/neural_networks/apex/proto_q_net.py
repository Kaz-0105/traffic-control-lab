from libs.torch_module import ExtendedModule
from objects.controllers.drl.neural_networks.blocks import MLPNet, buildMLP, hiddenLayerSizes, printGradientNorms
from objects.controllers.drl.road_observations import downstreamEnabled

import torch
import torch.nn as nn

class ProtoQNet(ExtendedModule):
    def __init__(self, master_agent, requires_grad=True, local_agent=None):
        """master_agent の Q ネットワーク。LocalAgent の推論用に作るときは local_agent を渡す（config と device はその LocalAgent のものを使う）。"""
        super().__init__()
        
        self.master_agent = master_agent
        agent = master_agent
        if local_agent is not None:
            self.local_agent = local_agent
            agent = local_agent
        
        self.config = agent.config
        self.device = agent.device

        self._initProps()
        self._makeNetwork()

        if self.init_weights_flg:
            self.apply(self._initWeights)
            self._initOptimisticWeights()
        
        for param in self.parameters():
            param.requires_grad = requires_grad
        return
    
    @property
    def vehicle_flg(self):
        return self.num_features_map['vehicle'][self.num_roads] != 0
    
    def _initProps(self):
        # set information from master_agent
        self.num_roads = self.master_agent.get('num_roads')
        self.num_max_phases = self.master_agent.get('num_max_phases')
        self.num_action_phases = self.master_agent.get('num_action_phases')
        self.num_lanes_map = self.master_agent.get('num_lanes_map')
        
        # set network initialization information
        drl_info = self.config.get('drl_info')
        self.init_weights_flg = drl_info['architecture']['common']['initialization']['type'] is not None
        if self.init_weights_flg:
            self.init_weights_type = drl_info['architecture']['common']['initialization']['type']
            self.activation_function = drl_info['architecture']['common']['activation_function']['type']
            if self.activation_function == 'leaky_relu':
                self.alpha = drl_info['architecture']['common']['activation_function']['leaky_relu']['alpha']

        # set num_features_map
        self.num_features_map = self.config.get('num_features_map')

        # downstream roads (docs/design/downstream-state.md)
        self.downstream_flg = downstreamEnabled(drl_info)
        return
    
    def _makeNetwork(self):
        self.network_map = nn.ModuleDict()

        # sub-networks for input roads (vehicle -> lane -> lanes -> road)
        self._makeRoadNetworks(self.network_map, road_feature_name='road')

        # sub-networks for downstream roads (same structure, weights are not shared)
        if self.downstream_flg:
            self.network_map['downstream'] = nn.ModuleDict()
            self._makeRoadNetworks(self.network_map['downstream'], road_feature_name='downstream_road')

        num_road_outputs_map = {
            road_id: self.network_map['road'][str(self.num_lanes_map[road_id])].get('num_outputs')
            for road_id in range(1, self.num_roads + 1)
        }
        if self.downstream_flg:
            for road_id in range(1, self.num_roads + 1):
                num_road_outputs_map[f"downstream_{road_id}"] = self.network_map['downstream']['road'][str(self.num_lanes_map[road_id])].get('num_outputs')

        self.network_map['roads'] = RoadsNet(
            config=self.config,
            num_road_outputs_map=num_road_outputs_map,
        )

        self.network_map['intersection_encoder'] = IntersectionEncoderNet(
            config=self.config,
            num_roads=self.num_roads,
        )

        self.network_map['intersection'] = IntersectionNet(
            config=self.config,
            num_roads_outputs=self.network_map['roads'].get('num_outputs'),
            num_phase_outputs=self.network_map['intersection_encoder'].get('num_outputs'),
        )

        self.network_map['dueling'] = DuelingNet(
            config=self.config,
            num_intersection_outputs=self.network_map['intersection'].get('num_outputs'),
            num_actions=self.num_action_phases,
        )
        return
    
    def _makeRoadNetworks(self, network_map, road_feature_name):
        """道路 1 本分のサブネットワーク（車両 → 車線 → 車線の集まり → 道路）を network_map に作る。"""
        if self.vehicle_flg:
            network_map['vehicle_encoder'] = VehicleEncoderNet(
                config=self.config, 
                num_roads=self.num_roads,
            )

            network_map['vehicles'] = VehiclesNet(
                config=self.config,
                num_vehicle_outputs=network_map['vehicle_encoder'].get('num_outputs'),
            )

        network_map['lane_encoder'] = LaneEncoderNet(
            config=self.config,
        )
        
        network_map['lane'] = LaneNet(
            config=self.config,
            num_vehicles_outputs=network_map['vehicles'].get('num_outputs') if 'vehicles' in network_map else 0,
            num_lane_encoder_outputs=network_map['lane_encoder'].get('num_outputs'),
        )

        network_map['lanes'] = nn.ModuleDict()
        for road_id in range(1, self.num_roads + 1):
            num_lanes = self.num_lanes_map[road_id]

            # num_lanes (int) is never in the ModuleDict (str keys), so the sub-network is remade each time (kept as is)
            if num_lanes in network_map['lanes']:
                continue

            network_map['lanes'][str(num_lanes)] = LanesNet(
                config=self.config,
                num_lane_outputs=network_map['lane'].get('num_outputs'),
                num_lanes=num_lanes,
            )

        network_map['road_encoder'] = RoadEncoderNet(
            config=self.config,
            num_roads=self.num_roads,
            feature_name=road_feature_name,
        )

        network_map['road'] = nn.ModuleDict()
        for road_id in range(1, self.num_roads + 1):
            num_lanes = self.num_lanes_map[road_id]

            if num_lanes in network_map['road']:
                continue

            network_map['road'][str(num_lanes)] = RoadNet(  
                config=self.config,
                num_lanes=num_lanes,
                num_lanes_outputs=network_map['lanes'][str(num_lanes)].get('num_outputs'),
                num_road_encoder_outputs=network_map['road_encoder'].get('num_outputs'),
            )
        return

    def _initWeights(self, module):
        if not isinstance(module, nn.Linear):
            return
        
        if self.init_weights_type == 'xavier':
            nn.init.xavier_uniform_(module.weight)

        elif self.init_weights_type == 'he':
            if self.activation_function == 'relu':
                nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
            elif self.activation_function == 'leaky_relu':
                nn.init.kaiming_uniform_(module.weight, a=self.alpha, nonlinearity='leaky_relu')

        if module.bias is not None:
            nn.init.constant_(module.bias, 0.1)

        return
    
    def _initOptimisticWeights(self):
        for part in ['value', 'advantage']:
            final_layer = self.network_map['dueling'].network_map[part][-1]
            if isinstance(final_layer, nn.Linear):
                nn.init.constant_(final_layer.bias, 10.0)
        return
    
    def _showSubNetworksInfo(self, network_map, type):
        for sub_network_name in network_map:
            if sub_network_name in ['lanes', 'road']:
                for num_lanes in network_map[sub_network_name]:
                    network_map[sub_network_name][num_lanes].showInfo(type)
            elif sub_network_name == 'downstream':
                print('downstream roads:')
                self._showSubNetworksInfo(network_map[sub_network_name], type)
            else:
                network_map[sub_network_name].showInfo(type)
        return

    def _showInfo(self, type):
        print('==============================================')
        if type == 'gradient':
            print('status: check gradients')
            print(f"master agent id: {self.master_agent.get('id')}")
            
            self._showSubNetworksInfo(self.network_map, 'gradient')

        elif type == 'parameters':
            print('status: number of model parameters')
            print(f"master agent id: {self.master_agent.get('id')}")

            self._showSubNetworksInfo(self.network_map, 'parameters')

            total_params = sum(p.numel() for p in self.parameters())
            print(f"total parameters: {total_params}")

        else:
            raise NotImplementedError(f"Not supported type: {type}")

        return

    def _encodeRoads(self, network_map, roads_states):
        """道路ごとに車両 → 車線 → 車線の集まり → 道路の順にエンコードし，道路の出力（batch, road features）のリストを返す。"""
        roads_inputs = []
        for road_id in range(1, self.num_roads + 1):
            road_states = roads_states[f"road_{road_id}"]
            lanes_inputs = []
            for lane_id in range(1, self.num_lanes_map[road_id] + 1):
                lane_states = road_states['lanes'][f"lane_{lane_id}"]
                if self.vehicle_flg:
                    # get vehicles_outputs (batch, vehicles features)
                    vehicle_outputs = network_map['vehicle_encoder'](lane_states['vehicles'])
                    vehicle_outputs = vehicle_outputs.view(vehicle_outputs.size(0), -1)
                    vehicles_outputs = network_map['vehicles'](vehicle_outputs)

                # get lane_encoder_outputs (batch, lane_encoder features)
                lane_encoder_outputs = network_map['lane_encoder'](lane_states['lane'])

                # get lane_outputs (batch, lane features)
                if self.vehicle_flg:
                    lane_inputs = torch.cat([
                        vehicles_outputs, 
                        lane_encoder_outputs
                    ], dim=1)
                    lane_outputs = network_map['lane'](lane_inputs)
                else:
                    lane_outputs = network_map['lane'](lane_encoder_outputs)
                
                # append lane_outputs to lanes_inputs
                lanes_inputs.append(lane_outputs)

            # get lanes_outputs (batch, lanes features)
            lanes_inputs = torch.cat(lanes_inputs, dim=1)
            lanes_outputs = network_map['lanes'][str(self.num_lanes_map[road_id])](lanes_inputs)

            # get road_encoder_outputs (batch, road_encoder features)
            road_encoder_outputs = network_map['road_encoder'](road_states['road'])

            # get road_outputs (batch, road features)
            road_inputs = torch.cat([
                lanes_outputs,
                road_encoder_outputs
            ], dim=1)
            road_outputs = network_map['road'][str(self.num_lanes_map[road_id])](road_inputs)

            # append road_outputs to roads_inputs
            roads_inputs.append(road_outputs)
        return roads_inputs

    def forward(self, states):
        roads_inputs = self._encodeRoads(self.network_map, states['roads'])

        # downstream roads are placed after the input roads (docs/design/downstream-state.md)
        if self.downstream_flg:
            roads_inputs.extend(self._encodeRoads(self.network_map['downstream'], states['downstream_roads']))
        
        # get roads_outputs (batch, roads features)
        roads_inputs = torch.cat(roads_inputs, dim=1)
        roads_outputs = self.network_map['roads'](roads_inputs)

        # get intersection_encoder_outputs (batch, phase features)
        intersection_encoder_outputs = self.network_map['intersection_encoder'](states['intersection'])

        # get intersection_outputs (batch, intersection features)
        intersection_inputs = torch.cat([roads_outputs, intersection_encoder_outputs], dim=1)
        intersection_outputs = self.network_map['intersection'](intersection_inputs)

        # get value_output and advantage_outputs (batch, num_actions)
        value_output, advantage_outputs = self.network_map['dueling'](intersection_outputs)

        # get q_values (batch, num_actions) 
        q_values = value_output + (advantage_outputs - advantage_outputs.mean(dim=1, keepdim=True))

        return q_values
    
    def showInfo(self, type):
        self._showInfo(type)
        return
    
class VehicleEncoderNet(MLPNet):
    """車両 1 台分の特徴量を読む。最終層の後の活性化関数は，隠れ層が 0 のときだけ付ける（今の挙動）。"""

    def __init__(self, config, num_roads):
        super().__init__(
            config,
            num_inputs=config.get('num_features_map')['vehicle'][num_roads],
            layer_key='vehicle_encoder',
            gradient_title='vehicle encoder network',
            parameters_title='vehicle network parameters',
            final_activation='without_hidden_layers',
        )
        return


class VehiclesNet(MLPNet):
    """車線 1 本の車両（決まった数の枠）の出力を並べたものを読む。"""

    def __init__(self, config, num_vehicle_outputs):
        num_vehicles = config.get('drl_info')['state']['vehicle']['number']
        super().__init__(
            config,
            num_inputs=num_vehicles * num_vehicle_outputs,
            layer_key='vehicles',
            gradient_title='vehicles network',
            parameters_title='vehicles network parameters',
        )
        self.num_vehicles = num_vehicles
        return

    def forward(self, x):
        # xは（batch_size × num_lanes × num_roads, num_features）のテンソル
        return self.net(x)


class LaneEncoderNet(MLPNet):
    """車線 1 本分の特徴量を読む。"""

    def __init__(self, config):
        super().__init__(
            config,
            num_inputs=config.get('num_features_map')['lane'],
            layer_key='lane_encoder',
            gradient_title='lane encoder network',
            parameters_title='lane encoder network parameters',
        )
        return


class LaneNet(MLPNet):
    """車線 1 本分の，車両群の出力と車線の出力をつないだものを読む。"""

    def __init__(self, config, num_vehicles_outputs, num_lane_encoder_outputs):
        super().__init__(
            config,
            num_inputs=num_vehicles_outputs + num_lane_encoder_outputs,
            layer_key='lane',
            gradient_title='lane network',
            parameters_title='lane network parameters',
        )
        return


class LanesNet(MLPNet):
    """道路 1 本の車線（num_lanes 本）の出力を並べたものを読む。"""

    def __init__(self, config, num_lane_outputs, num_lanes):
        super().__init__(
            config,
            num_inputs=num_lanes * num_lane_outputs,
            layer_key='lanes',
            gradient_title=f"lanes network (num lanes = {num_lanes})",
            parameters_title=f"lanes network parameters (num lanes = {num_lanes})",
        )
        self.num_lanes = num_lanes
        return


class RoadEncoderNet(MLPNet):
    """道路 1 本分の特徴量を読む。feature_name は 'road'（流入）か 'downstream_road'（下流）。"""

    def __init__(self, config, num_roads, feature_name='road'):
        super().__init__(
            config,
            num_inputs=config.get('num_features_map')[feature_name][num_roads],
            layer_key='road_encoder',
            gradient_title='road encoder network',
            parameters_title='road encoder network parameters',
        )
        self.feature_name = feature_name
        return


class RoadNet(MLPNet):
    """道路 1 本分の，車線群の出力と道路の出力をつないだものを読む。"""

    def __init__(self, config, num_lanes_outputs, num_lanes, num_road_encoder_outputs):
        super().__init__(
            config,
            num_inputs=num_lanes_outputs + num_road_encoder_outputs,
            layer_key='road',
            gradient_title=f"road network (num lanes = {num_lanes})",
            parameters_title=f"road network parameters (num lanes = {num_lanes})",
        )
        self.num_lanes = num_lanes
        return


class RoadsNet(MLPNet):
    """すべての道路（下流を含む）の出力を並べたものを読む。"""

    def __init__(self, config, num_road_outputs_map):
        super().__init__(
            config,
            num_inputs=sum(num_road_outputs_map.values()),
            layer_key='roads',
            gradient_title='roads network',
            parameters_title='roads network parameters',
        )
        return


class IntersectionEncoderNet(MLPNet):
    """交差点の特徴量（今のフェーズなど）を読む。"""

    def __init__(self, config, num_roads):
        super().__init__(
            config,
            num_inputs=config.get('num_features_map')['intersection'][num_roads],
            layer_key='intersection_encoder',
            gradient_title='intersection encoder network',
            parameters_title='intersection encoder network parameters',
        )
        return


class IntersectionNet(MLPNet):
    """道路群の出力と交差点の出力をつないだものを読む。"""

    def __init__(self, config, num_roads_outputs, num_phase_outputs):
        super().__init__(
            config,
            num_inputs=num_roads_outputs + num_phase_outputs,
            layer_key='intersection',
            gradient_title='intersection network',
            parameters_title='intersection network parameters',
        )
        return


class DuelingNet(ExtendedModule):
    """交差点の出力から，状態価値（value，出力 1）と行動ごとの advantage（出力は行動数）を出す。

    どちらも最終層の後に活性化関数を付けない。隠れ層は num_inputs から，丸める前の
    num_inputs * 圧縮率 に向かって幅を変える（今の挙動）。
    """

    PARTS = ('value', 'advantage')

    def __init__(self, config, num_intersection_outputs, num_actions):
        super().__init__()

        self.config = config

        architecture = self.config.get('drl_info')['architecture']
        self.activation_info = architecture['common']['activation_function']
        self.num_hidden_layers = architecture['proto']['hidden_layers']['number']['dueling']
        self.compression_type = architecture['proto']['compression']['type']
        self.compression_rate = architecture['proto']['compression']['rate']['dueling']

        self.num_inputs = num_intersection_outputs
        self.num_outputs_map = {
            'value': 1,
            'advantage': num_actions,
        }
        self.hidden_sizes = hiddenLayerSizes(
            self.num_inputs,
            self.num_inputs * self.compression_rate,
            self.num_hidden_layers,
            self.compression_type,
        )

        self.network_map = nn.ModuleDict()
        for part in self.PARTS:
            self.network_map[part] = buildMLP(
                self.num_inputs,
                self.num_outputs_map[part],
                self.hidden_sizes,
                self.activation_info,
                final_activation=False,
            )
        return

    def forward(self, x):
        return self.network_map['value'](x), self.network_map['advantage'](x)

    def showInfo(self, type):
        if type == 'gradient':
            for part in self.PARTS:
                printGradientNorms(f"{part} network", self.network_map[part])

        elif type == 'parameters':
            for part in self.PARTS:
                num_params = sum(p.numel() for p in self.network_map[part].parameters())
                print(f"{part} network parameters: {num_params}")

        else:
            raise NotImplementedError(f"Not supported type: {type}")

        return
