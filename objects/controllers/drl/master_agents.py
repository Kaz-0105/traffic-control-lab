from config.config import dataDirPath
from libs.container import Container
from libs.object import Object
from objects.controllers.drl import action_phases, checkpoint
from objects.controllers.drl.buffers.apex_buffer import ApexBuffer
from objects.network.intersections import Intersections
from objects.controllers.drl.local_agents import LocalAgents
from objects.controllers.drl.neural_networks.apex.proto_q_net import ProtoQNet
from objects.controllers.drl.run_record import recordRun

import torch
import torch.optim as optim
import torch.nn as nn
import numpy as np
import pandas as pd
import yaml
import copy


# simulator_* を選ぶときに比べない設定（バックエンドの設定は保存先のディレクトリで分ける）
DRL_SIMULATOR_IGNORED_KEYS = (
    'control_method', 'seed', 'layout_name', 'inflow_name', 'turn_ratio_name', 'simulation_time', 'max_workers', 'debug',
    'config_change', 'backend', 'sumo',
)


def drlSimulatorIdentity(simulator_info):
    """data/drl/simulator_*/config.yaml と比べる設定"""
    return {
        key: copy.deepcopy(value) for key, value in simulator_info.items() if key not in DRL_SIMULATOR_IGNORED_KEYS
    }


def drlDataDirPath(root_dir_path, simulator_info):
    """DRL の学習データの置き場。Vissim は data/drl，SUMO は data/sumo/drl（D9）"""
    return dataDirPath(root_dir_path, simulator_info.get('backend', 'vissim')) / 'drl'


def checkSaveDirsUnique(config_dir_paths):
    duplicated = sorted({str(path) for path in config_dir_paths if config_dir_paths.count(path) > 1})
    if duplicated:
        raise ValueError(f"形の違う交差点が同じ保存先を使おうとしています: {', '.join(duplicated)}")


class MasterAgents(Container):
    def __init__(self, network, device):
        super().__init__()

        self.config = network.config
        self.executor = network.executor
        self.shared_resources = network.shared_resources
        self.device = device
        self.network = network

        self._initElements()
        return
    
    @property
    def finish_flg(self):
        return any(agent.get('finish_flg') for agent in self.getAll())
    
    def _initElements(self):
        # make master agent objects
        for intersection in self.network.intersections.getAll():
            num_roads = intersection.get('num_roads')
            num_lanes_tuple = intersection.get('num_lanes_tuple')

            if intersection.master_agent is not None:
                continue

            self.add(MasterAgent(
                master_agents=self, 
                num_roads=num_roads,
                num_lanes_tuple=num_lanes_tuple,
            ))

        # 同じ保存先に 2 つの MasterAgent が書くと，互いに上書きしてしまう
        if self.config.get('drl_info')['simulation_type'] == 'train':
            checkSaveDirsUnique([agent.get('config_dir_path') for agent in self.getAll()])
        return
    
    def update(self, type):
        for agent in self.getAll():
            self.executor.submit(agent.update, type)
        self.executor.wait()
        return
    
    def train(self):
        for master_agent in self.getAll():
            self.executor.submit(master_agent.train)
        self.executor.wait()
        return
    
    def save(self):
        for master_agent in self.getAll():
            self.executor.submit(master_agent.save)
        self.executor.wait()
        return

    def showInfo(self, type):
        for master_agent in self.getAll():
            self.executor.submit(master_agent.showInfo, type)
        self.executor.wait()
        return

class MasterAgent(Object):
    def __init__(self, master_agents, num_roads, num_lanes_tuple):
        super().__init__()

        self.config = master_agents.config
        self.executor = master_agents.executor
        self.shared_resources = master_agents.shared_resources
        self.device = master_agents.device
        self.master_agents = master_agents
        self.network = master_agents.network

        self._initProps(num_roads, num_lanes_tuple)
        self._connectObjects()
        
        # load saved data (ex. model parameters, training session information)
        self._loadSavedData()

        # validation check
        self._validation()
        
        return
    
    @property
    def learning_data_list(self):
        learning_data_list = []
        for local_agent in self.local_agents.getAll():
            learning_data_list.extend(local_agent.get('learning_data_list'))
        return learning_data_list
    
    @property
    def finish_flg(self):
        if self.simulation_type == 'test':
            return True
        
        elif self.simulation_type == 'train':
            if self.stop_type == 'interval':
                return self.episode % self.stop_interval == 0
            elif self.stop_type == 'episode':
                return self.episode == self.stop_episode
            else:
                raise NotImplementedError(f"Not supported stop type: {self.stop_type}")
        
        else:
            raise NotImplementedError(f"Not supported DRL type: {self.simulation_type}")
        
    @property
    def avg_total_reward(self):
        sum_total_reward = 0
        for local_agent in self.local_agents.getAll():
            total_reward = local_agent.get('total_reward')
            sum_total_reward += total_reward
        return sum_total_reward / self.local_agents.count()
    
    def _initProps(self, num_roads, num_lanes_tuple):
        # set id and num_roads
        self.id = self.master_agents.count() + 1
        self.num_roads = num_roads

        # set layout_name, inflow_name and turn_ratio_name
        self.simulation_id = self.network.simulation.get('id')
        self.layout_name = self.network.simulation.get('layout_name')
        self.inflow_name = self.network.simulation.get('inflow_name')
        self.turn_ratio_name = self.network.simulation.get('turn_ratio_name')
        self.simulation_time = self.network.simulation.get('simulation_time')
        self.seed = self.network.simulation.get('seed')
        
        # get phases_df_map
        phases_df_map = self.config.get('phases_df_map')

        # set num_max_phases (size of the phase state), num_action_phases (size of the output layer), and active_phase_list
        self.num_max_phases = len(phases_df_map[self.num_roads])
        self.num_action_phases = action_phases.resolveNumActionPhases(
            self.config.get('drl_info').get('action_phases'), self.num_roads, self.num_max_phases,
        )
        self.active_phase_list = action_phases.selectActivePhases(phases_df_map[self.num_roads], self.num_action_phases)

        # set num_lanes_map
        self.num_lanes_map = {}
        for road_id in range(1, self.num_roads + 1):
            self.num_lanes_map[road_id] = num_lanes_tuple[road_id - 1]
        
        # set drl information
        drl_info = self.config.get('drl_info')
        self.simulation_type = drl_info['simulation_type']
        
        # set training information
        self.num_batches = drl_info['training']['batch']['number']
        self.batch_size = drl_info['training']['batch']['size']
        self.num_epochs = drl_info['training']['epoch']
        self.learning_rate = float(drl_info['training']['learning_rate'])
        self.weight_decay = float(drl_info['training']['weight_decay'])
        self.norm_clip = float(drl_info['training']['norm_clip'])

        # set stop information
        self.stop_type = drl_info['stop']['type']
        if self.stop_type == 'episode':
            self.stop_episode = drl_info['stop']['episode']
        elif self.stop_type == 'interval':
            self.stop_interval = drl_info['stop']['interval']
        else:
            raise NotImplementedError(f"Not supported stop type: {self.stop_type}")

        # set framework information
        self.td_steps = drl_info['framework']['apex']['td_steps']
        self.update_interval = drl_info['framework']['apex']['target_network']['update_interval']
        self.reset_flg = drl_info['framework']['apex']['buffer']['priority']['reset']['type'] == 'target'

        # set checkpoint information
        self.test_checkpoint = drl_info.get('test_checkpoint', 'latest')
        self.checkpoint_interval = self.config.get('save_info').get('drl', {}).get('checkpoint_interval')

        # set architecture information
        self.architecture = drl_info['architecture']['type']

        # set state information
        self.state_info = copy.deepcopy(drl_info['state'])
        del self.state_info['vehicle']['number']
        
        # set reward information
        self.gamma = float(drl_info['reward']['common']['gamma'])

        # set symmetry_phase_map
        self.symmetry_phase_map = {}
        symmetry_phases_df_map = self.config.get('symmetry_phases_df_map')
        if self.num_roads == 4:
            tmp_tags = symmetry_phases_df_map[self.num_roads]
            for _, tmp_tag in tmp_tags.iterrows():
                phase_id = tmp_tag['phase_id']
                symmetry_phase_id = tmp_tag['symmetry_phase_id']
                symmetry_type = tmp_tag['type']

                if phase_id not in self.symmetry_phase_map:
                    self.symmetry_phase_map[phase_id] = {}

                self.symmetry_phase_map[phase_id][symmetry_type] = symmetry_phase_id
        else:
            raise NotImplementedError(f"Not supported number of roads: {self.num_roads}")

        # data augmentation rotates actions, so they must stay within the output layer
        if drl_info['data_augmentation']['flg']:
            action_phases.checkSymmetryClosed(self.symmetry_phase_map, self.num_action_phases)

        # set save_dir_path_map
        self._initSaveDirPathMap()

        # set update_count, episode, and session_df
        self.update_count = 0
        self.episode = 1
        self.session_df = None
        self.active_phases_df = None
        self.epsilon_record_df = None
        return
    
    def _initSaveDirPathMap(self):
        self.save_dir_path_map = {}

        # get drl_dir_path（SUMO の学習データは Vissim と分ける）
        root_dir_path = self.network.get('root_dir_path')
        drl_dir_path = drlDataDirPath(root_dir_path, self.config.get('simulator_info'))
        drl_dir_path.mkdir(parents=True, exist_ok=True)

        # get simulator_info
        simulator_info = drlSimulatorIdentity(self.config.get('simulator_info'))
        
        # get drl_info
        drl_info = copy.deepcopy(self.config.get('drl_info'))

        drl_info.pop('simulation_type')
        drl_info.pop('num_phases')
        drl_info.pop('stop')
        drl_info.pop('training')
        drl_info.pop('data_augmentation')
        drl_info.pop('test_checkpoint', None)

        # run_name を書いたときだけ保存先を分ける（書かなければ，この項目がなかったころの config_* と一致する）
        if drl_info.get('run_name') is None:
            drl_info.pop('run_name', None)

        # keep the identity of models that use all phases (saved before action_phases existed)
        drl_info.pop('action_phases', None)
        if self.num_action_phases != self.num_max_phases:
            drl_info['action_phases'] = self.num_action_phases

        saved_framework_info = drl_info['framework']
        for key in copy.deepcopy(drl_info['framework']):
            if key == 'type':
                continue
            if key == drl_info['framework']['type']:
                continue
            drl_info['framework'].pop(key)

        if drl_info['framework']['type'] == 'apex':
            drl_info['framework']['apex'].pop('local_agent')
            drl_info['framework']['apex'].pop('target_network')
            drl_info['framework']['apex']['buffer'].pop('priority')
        else:
            raise NotImplementedError(f"Not supported framework type: {saved_framework_info['type']}")
        
        drl_info.pop('action')

        for key in copy.deepcopy(drl_info['reward']):
            if key == 'type':
                continue
            if key == 'common':
                continue
            if key == drl_info['reward']['type']:
                continue
            drl_info['reward'].pop(key)
        
        for key in copy.deepcopy(drl_info['architecture']):
            if key == 'type':
                continue
            if key == 'common':
                continue
            if key == drl_info['architecture']['type']:
                continue
            drl_info['architecture'].pop(key)

        for key in copy.deepcopy(drl_info['architecture']['common']['activation_function']):
            if key == 'type':
                continue
            if key == drl_info['architecture']['common']['activation_function']['type']:
                continue
            drl_info['architecture']['common']['activation_function'].pop(key)
        
        # get target simulator_dir_path
        found_flg = False
        for simulator_dir_path in drl_dir_path.glob('simulator_*'):
            config_file_path = simulator_dir_path / 'config.yaml'
            if not config_file_path.exists():
                continue

            with open(config_file_path, 'r', encoding='utf-8') as f:
                simulator_yaml = yaml.safe_load(f)
            
            if simulator_yaml == simulator_info:
                found_flg = True
                break
        
        if not found_flg:
            simulator_id = 1
            while True:
                simulator_dir_path = drl_dir_path / f"simulator_{simulator_id}"
                if not simulator_dir_path.exists():
                    simulator_dir_path.mkdir(parents=True, exist_ok=False)
                    config_file_path = simulator_dir_path / 'config.yaml'
                    with config_file_path.open('w', encoding='utf-8') as f:
                        yaml.dump(simulator_info, f)
                    break
                simulator_id += 1
        
        # get target config_dir_path
        found_flg = False    
        for config_dir_path in simulator_dir_path.glob('config_*'):
            config_file_path = config_dir_path / 'config.yaml'
            if not config_file_path.exists():
                continue

            with open(config_file_path, 'r', encoding='utf-8') as f:
                config_yaml = yaml.safe_load(f)

            # check intersection shape
            for start_road_id in range(1, self.num_roads + 1):
                drl_info['shape'] = [self.num_lanes_map[((tmp_id - 1) // self.num_roads) + 1] for tmp_id in range(start_road_id, start_road_id + self.num_roads)]
                if config_yaml == drl_info:
                    found_flg = True
                    break
            
            # if found_flg is true, break the loop
            if found_flg:
                break
        
        if not found_flg:
            # reset shape information
            drl_info['shape'] = [self.num_lanes_map[road_id] for road_id in range(1, self.num_roads + 1)]

            # search empty config directory
            config_id = 1
            while True:
                config_dir_path = simulator_dir_path / f"config_{config_id}"
                if not config_dir_path.exists():
                    config_dir_path.mkdir(parents=True, exist_ok=False)
                    config_file_path = config_dir_path / 'config.yaml'
                    with config_file_path.open('w', encoding='utf-8') as f:
                        yaml.dump(drl_info, f)
                    break
                config_id += 1
        
        # set save_dir_path_map
        self.config_dir_path = config_dir_path
        self.save_dir_path_map = {
            'model': config_dir_path / 'model',
            'buffer': config_dir_path / 'buffer',
            'session': config_dir_path / 'session',
        }
        for path in self.save_dir_path_map.values():
            path.mkdir(parents=True, exist_ok=True)

        return
    
    def _connectObjects(self):
        # set intersections (the intersections with the same numbers of lanes as this master agent)
        self.intersections = Intersections(self)
        num_lanes_tuple = tuple(self.num_lanes_map[road_id] for road_id in range(1, self.num_roads + 1))
        for intersection in self.network.intersections.getAll():
            if intersection.get('num_lanes_tuple') == num_lanes_tuple:
                self.intersections.add(intersection)
                intersection.master_agent = self

        # set local_agents (LocalAgents._connectObjects())
        self.local_agents = LocalAgents.forMasterAgent(self)
        
        # set model and target_model
        if self.architecture == 'proto':
            self.model = ProtoQNet(self, requires_grad=True)
            self.model.showInfo('parameters')
        else:
            raise NotImplementedError(f"Not supported architecture: {self.architecture}")
        self.model.train()
        self.model.to(self.device)

        if self.architecture == 'proto':
            self.target_model = ProtoQNet(self, requires_grad=False)
        else:
            raise NotImplementedError(f"Not supported architecture: {self.architecture}")
        self.target_model.eval()
        self.target_model.to(self.device)

        # set buffer
        self.buffer = ApexBuffer(self)

        # set optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(), 
            lr=self.learning_rate, 
            weight_decay=self.weight_decay
        )
        return

    @property
    def carryover_name(self):
        """エピソード間の引き継ぎのキー。交差点の形ごとに分ける"""
        return f"drl_carryover:{self.config_dir_path}"

    def _loadSavedData(self):
        if self.simulation_type == 'test':
            state_dict = checkpoint.loadTestModel(self.config_dir_path, self.test_checkpoint, self.device)
            if state_dict is not None:
                self.model.load_state_dict(state_dict)
            self.target_model.load_state_dict(self.model.state_dict())
            return

        if self.simulation_id > 1 and self.shared_resources.has(self.carryover_name):
            # 同じ実行の前のエピソードから引き継ぐ
            carryover = self.shared_resources.get(self.carryover_name)
            for name in ('model', 'target_model', 'optimizer', 'update_count', 'session_df', 'active_phases_df', 'epsilon_record_df'):
                self.set(name, carryover[name])
            self.buffer.setState(carryover['buffer'])
        else:
            state = checkpoint.loadCheckpoint(self.config_dir_path, self.device)
            if state is None:
                self.target_model.load_state_dict(self.model.state_dict())
            else:
                self.model.load_state_dict(state['model'])
                self.target_model.load_state_dict(state['target_model'])
                if state['optimizer'] is not None:
                    self.optimizer.load_state_dict(state['optimizer'])
                self.update_count = state['update_count']
                self.buffer.setState(state['buffer'])
                for name in checkpoint.SESSION_FILE_NAMES:
                    self.set(f"{name}_df", state['session'].get(name))
                checkpoint.restoreDerivedFiles(self.config_dir_path, state)

        if self.session_df is not None:
            self.episode = len(self.session_df) + 1
        self.buffer.startEpisode(self.episode)
        if self.simulation_id == 1:
            recordRun(self.save_dir_path_map['session'], self.network.get('root_dir_path'), self.episode)
        return
    
    def _validation(self):
        # stop episode check
        if self.simulation_type == 'train' and self.stop_type == 'episode':
            if self.episode > self.stop_episode:
                raise ValueError(f"Invalid stop episode: current episode = {self.episode}, stop episode = {self.stop_episode}")
        return
    
    def _toDevice(self, data):
        if isinstance(data, dict):
            return {key: self._toDevice(value) for key, value in data.items()}
        elif isinstance(data, list):
            return [self._toDevice(item) for item in data]
        elif isinstance(data, torch.Tensor):
            return data.to(self.device)
        else:
            return data
        
    def _showInfo(self, type, loss_list_map = None):
        print('==============================================')
        if type == 'training':
            print('status: training results')
            print(f"master agent id: {self.id}")
            print(f"update count: {self.update_count}/{self.update_interval}")

            for epoch, avg_loss in enumerate(loss_list_map['avg'], start=1):
                print(f"epoch [{epoch}/{self.num_epochs}]: average loss = {avg_loss:.3f}")

        elif type == 'result':
            print('status: total rewards')
            print(f"master agent id: {self.id}")
            print(f"average total reward: {self.avg_total_reward:.1f}")

        else:
            raise NotImplementedError(f"Not supported info type: {type}")
        
        return
    
    def _updateSession(self):
        # get queue_length (average of max queue length of all intersections and all time steps)
        queue_records_map = self.network.get('queue_records_map')
        max_queue_series = pd.concat(
            [queue_record['max'] for queue_record in queue_records_map['intersections'].values()], 
            axis=1
        ).mean(axis=1)
        max_queue_length = max_queue_series.mean()
        avg_queue_series = pd.concat(
            [queue_record['avg'] for queue_record in queue_records_map['intersections'].values()],
            axis=1
        ).mean(axis=1)
        avg_queue_length = avg_queue_series.mean()

        # 抽出の偏り（|TD 誤差| の上位・下位 10% が選ばれた回数の比と，下位 10% の平均に対する割合）
        sampling_stats = self.buffer.getStats()

        # update session_df
        session_row = pd.DataFrame({
            'episode': self.episode,
            'total_reward': self.avg_total_reward,
            'max_queue_length': max_queue_length,
            'avg_queue_length': avg_queue_length,
            'update_interval': self.update_interval,
            'new_data_count': self.buffer.get('new_data_count'),
            'num_batches': self.buffer.get('num_batches'),
            'batch_size': self.buffer.get('batch_size'),
            'num_epochs': self.num_epochs,
            'learning_rate': self.learning_rate,
            'weight_decay': self.weight_decay,
            'layout': self.layout_name,
            'inflow': self.inflow_name,
            'turn_ratio': self.turn_ratio_name,
            'simulation_time': self.simulation_time,
            'seed': self.seed,
            'sampling_top_bottom_ratio': sampling_stats.get('top_bottom_ratio', np.nan),
            'sampling_bottom_share': sampling_stats.get('bottom_share', np.nan),
        }, index=[0])
        if self.session_df is None:
            self.session_df = session_row.copy()
        else:
            self.session_df = pd.concat([self.session_df, session_row], ignore_index=True)

        # update active_phases_df
        active_phases_info = {'episode': self.episode}
        for phase_id in range(1, self.num_max_phases + 1):
            if phase_id in self.active_phase_list:
                active_phases_info[f"phase_{phase_id}"] = 1
            else:
                active_phases_info[f"phase_{phase_id}"] = 0
        active_phases_row = pd.DataFrame(active_phases_info, index=[0])

        if self.active_phases_df is None:
            self.active_phases_df = active_phases_row.copy()
        else:
            self.active_phases_df = pd.concat([self.active_phases_df, active_phases_row], ignore_index=True)

        # update epsilons_df
        epsilon_info = {'episode': self.episode}
        for agent in self.local_agents.getAll():
            epsilon_info[f"intersection_{agent.intersection.get('id')}"] = agent.get('epsilon')
        epsilon_record_row = pd.DataFrame(epsilon_info, index=[0])

        if self.epsilon_record_df is None:
            self.epsilon_record_df = epsilon_record_row.copy()
        else:
            self.epsilon_record_df = pd.concat([self.epsilon_record_df, epsilon_record_row], ignore_index=True)
        return
    
    
    def update(self, type):
        if type == 'buffer':
            self.buffer.add(self.learning_data_list)
            self.clearLearningData()

        elif type == 'session':
            self._updateSession()

        else:
            raise NotImplementedError(f"Not supported update type: {type}")
        
        return
    
    def train(self):
        if self.simulation_type == 'test':
            return
        if not self.buffer.get('change_flg'):
            return

        # sample data from buffer
        data_ids, records, weights = self.buffer.sample(self.num_batches * self.batch_size)

        # if the number of data is smaller than batch size, do not train and return
        if len(data_ids) < self.batch_size:
            return
        
        loss_list_map = {key: [] for key in ['avg', 'max', 'min']}
        for epoch in range(1, self.num_epochs + 1):
            order = np.random.permutation(len(data_ids))
            td_error_list = []
            loss_list = []
            for batch in range(1, self.num_batches + 1):
                # when the number of data is smaller than batch size, break the loop
                if batch * self.batch_size > len(order):
                    break

                # get mini batch data
                batch_order = order[(batch - 1) * self.batch_size : batch * self.batch_size]
                batch_learning_data = self.buffer.toBatch(records[batch_order])
                batch_weights = torch.from_numpy(weights[batch_order]).to(self.device, torch.float32).unsqueeze(1)
                batch_learning_data = self._toDevice(batch_learning_data)

                self.optimizer.zero_grad()
                
                self.model.train()
                q_values = self.model(batch_learning_data['state']).gather(dim=1, index=(batch_learning_data['action'].long() - 1))
                
                self.model.eval()
                with torch.no_grad():
                    max_actions = self.model(batch_learning_data['next_state']).argmax(dim=1, keepdim=True)
                    target_q_values = self.target_model(batch_learning_data['next_state']).gather(dim=1, index=max_actions)
                    td_targets = batch_learning_data['cumulative_reward'] + (1 - batch_learning_data['done_flg']) * (self.gamma ** self.td_steps) * target_q_values
                self.model.train()

                td_errors = q_values - td_targets
                loss = (batch_weights * td_errors ** 2).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.norm_clip)
                self.optimizer.step()
                loss_list.append(loss.item())

                # synchronize target model if update interval is reached
                self.update_count += 1
                if self.update_count >= self.update_interval:
                    self.target_model.load_state_dict(self.model.state_dict())
                    self.update_count = 0

                    if self.reset_flg:
                        self.buffer.reset('priority')

                if self.update_count % 100 == 0:
                    self.model.showInfo('gradient')
                
                if epoch == self.num_epochs:
                    td_error_list.append(torch.abs(td_errors).squeeze(1).detach().cpu().numpy())

            # update avg_loss_list
            loss_list_map['avg'].append(np.mean(loss_list).item())
            loss_list_map['max'].append(np.max(loss_list).item())
            loss_list_map['min'].append(np.min(loss_list).item())
        
        # update priorities (only for the data used for training; the remainder smaller than batch size is not used)
        td_errors = np.concatenate(td_error_list)
        self.buffer.updatePriorities(data_ids[order[:len(td_errors)]], td_errors)
        
        # show training results and gradients
        self._showInfo('training', loss_list_map)

        # reset new_data_count
        self.buffer.reset('new_data_count')
        return
    
    def clearLearningData(self):
        for local_agent in self.local_agents.getAll():
            learning_data_list = local_agent.get('learning_data_list')
            learning_data_list.clear()
        
        return
            
    def save(self):
        # 最初に再開用の状態を書く。ここまで終われば，後で落ちても残りは次の開始時に作り直せる
        state = {
            'episode': self.episode,
            'update_count': self.update_count,
            'model': self.model.state_dict(),
            'target_model': self.target_model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'buffer': self.buffer.getState(),
            'session': {name: self.get(f"{name}_df") for name in checkpoint.SESSION_FILE_NAMES},
        }
        checkpoint.saveCheckpoint(self.config_dir_path, state)
        checkpoint.writeDerivedFiles(self.config_dir_path, state)
        if self.checkpoint_interval and self.episode % self.checkpoint_interval == 0:
            checkpoint.saveTorch(state['model'], checkpoint.historyPath(self.config_dir_path, self.episode))

        self.shared_resources.set(self.carryover_name, {
            'model': self.model,
            'target_model': self.target_model,
            'optimizer': self.optimizer,
            'update_count': self.update_count,
            'session_df': self.session_df,
            'active_phases_df': self.active_phases_df,
            'epsilon_record_df': self.epsilon_record_df,
            'buffer': state['buffer'],
        })
        return
    
    def showInfo(self, type):
        self._showInfo(type)
        return
        




    

            
    




