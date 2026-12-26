from libs.common import Common
from objects.controllers.drl.buffers.priority_sampler import PrioritySampler, SamplingSettings
from objects.controllers.drl.buffers.record_layout import RecordLayout
from objects.controllers.drl.road_observations import downstreamEnabled

import h5py
import numpy as np

DATA_FORMAT_VERSION = 2     # 1: 項目ごとのデータセット（convert.py で直す），2: 1 件 1 行の records


class ApexBuffer(Common):
    """学習データの置き場。中身は Dataset（ファイル），どれを学習に使うかは PrioritySampler が決める。"""

    def __init__(self, master_agent):
        super().__init__()

        self.config = master_agent.config
        self.master_agent = master_agent

        self._initProps()
        self.sampler = PrioritySampler(self.size, self.settings)
        self.dataset = Dataset(self)
        return
    
    @property
    def change_flg(self):
        return self.new_data_count >= self.threshold

    @property
    def current_size(self):
        return self.sampler.get('current_size')
    
    def _initProps(self):
        self.simulation_type = self.master_agent.get('simulation_type')

        drl_info = self.config.get('drl_info')
        buffer_info = drl_info['framework']['apex']['buffer']
        self.size = buffer_info['size']
        self.file_capacity = buffer_info['file_capacity']
        self.settings = SamplingSettings.fromPriorityInfo(buffer_info['priority'])

        # set training information
        self.threshold = drl_info['training']['threshold']
        self.batch_size = drl_info['training']['batch']['size']
        self.num_batches = drl_info['training']['batch']['number']

        self.dir_path = self.master_agent.get('save_dir_path_map')['buffer']

        self.new_data_count = 0
        self.next_data_id = 0
        return
    
    def _showInfo(self, type='update'):
        print('==============================================')
        if type == 'update':
            print(f"status: buffer update")
            print(f"number of new data: {self.new_data_count}/{self.threshold}")
            print(f"buffer size: {self.current_size}/{self.size}")
        elif type == 'reset':
            print(f"status: buffer priority reset")
            print(f"buffer size: {self.current_size}/{self.size}")
            print(f"priority value: {self.settings.initial_value}")
        else:
            raise NotImplementedError(f"Not supported type: {type}")
        return
    
    def add(self, learning_data_list):
        # test では学習しないので，データを残さない
        if len(learning_data_list) == 0 or self.simulation_type == 'test':
            return

        data_ids = (self.next_data_id + np.arange(len(learning_data_list))) % self.size
        self.dataset.write(data_ids, learning_data_list)
        self.sampler.add(data_ids)

        self.next_data_id = (self.next_data_id + len(learning_data_list)) % self.size
        self.new_data_count += len(learning_data_list)
        self._showInfo()
        return

    def sample(self, number=None):
        """(ID, 1 件 1 行の配列, 損失の重み) を返す。学習に渡す形には toBatch で直す。"""
        if number is None:
            number = self.batch_size * self.num_batches
        data_ids, weights = self.sampler.sample(number)
        return data_ids, self.dataset.read(data_ids), weights

    def toBatch(self, records):
        return self.dataset.get('layout').toBatch(records)
    
    def updatePriorities(self, data_ids, td_errors):
        """学習に使ったデータの ID と |TD 誤差|（同じ順）を渡す。"""
        if self.sampler.updatePriorities(data_ids, td_errors):
            self._showInfo('reset')
        return
    
    def reset(self, property_name):
        if property_name == 'new_data_count':
            self.new_data_count %= self.threshold
        elif property_name == 'priority':
            self.sampler.reset()
            self._showInfo('reset')
        else:
            raise NotImplementedError(f"Not supported property_name: {property_name}")
        return

    def startEpisode(self, episode):
        if self.settings.reset_type == 'episode' and episode % self.settings.reset_interval == 0:
            self.reset('priority')
        return

    def getStats(self):
        """抽出の偏り。直前のリセットまでの 1 周期（まだなら今の途中）の値。"""
        return self.sampler.get('last_stats') or self.sampler.getStats() or {}

    def getState(self):
        return {
            'new_data_count': self.new_data_count,
            'next_data_id': self.next_data_id,
            'sampler': self.sampler.getState(),
        }

    def setState(self, state):
        self.new_data_count = state['new_data_count']
        self.next_data_id = state['next_data_id']
        self.sampler.setState(state['sampler'])
        return


def dataFilePath(dir_path, file_id):
    return dir_path / f"data_{file_id}.h5"


def createDataFile(file_path, capacity, layout):
    with h5py.File(file_path, 'x') as data_obj:
        data_obj.attrs['format_version'] = DATA_FORMAT_VERSION
        data_obj.attrs['layout'] = layout.toJson()
        data_obj.create_dataset('records', shape=(capacity, layout.get('width')), dtype=np.float32)
    return


class Dataset(Common):
    """学習データを data_<番号>.h5 に 1 件 1 行で置く。ファイルは初めて書くときに作り，読み書きのときだけ開く。"""

    def __init__(self, buffer):
        super().__init__()
        master_agent = buffer.master_agent
        drl_info = buffer.config.get('drl_info')
        self.size = buffer.get('size')
        self.file_capacity = buffer.get('file_capacity')
        self.dir_path = buffer.get('dir_path')

        # {state の道路の集まりのキー: 道路の特徴量の数のキー}（下流の道路は docs/design/downstream-state.md）
        roads_feature_name_map = {'roads': 'road'}
        if downstreamEnabled(drl_info):
            roads_feature_name_map['downstream_roads'] = 'downstream_road'
        self.layout = RecordLayout.fromNetwork(
            master_agent.get('num_roads'), master_agent.get('num_lanes_map'), drl_info['state']['vehicle']['number'],
            buffer.config.get('max_num_features_map'), roads_feature_name_map,
        )
        self.checked_file_ids = set()
        return

    def _checkFile(self, file_id, data_obj):
        if file_id in self.checked_file_ids:
            return
        if data_obj.attrs.get('format_version') != DATA_FORMAT_VERSION:
            raise ValueError(
                f"以前の形の学習データです: {data_obj.filename}。"
                f"`uv run python -m objects.controllers.drl.convert` で変換してください（config/training/README.md）"
            )
        if data_obj.attrs['layout'] != self.layout.toJson():
            raise ValueError(f"学習データの項目が今の設定と違います: {data_obj.filename}")
        self.checked_file_ids.add(file_id)
        return

    def _iterFiles(self, data_ids):
        """(ファイルの番号, data_ids の中の位置) を返す。"""
        file_ids = data_ids // self.file_capacity + 1
        for file_id in np.unique(file_ids).tolist():
            yield file_id, np.flatnonzero(file_ids == file_id)

    def write(self, data_ids, learning_data_list):
        data_ids = np.asarray(data_ids, dtype=np.int64)
        records = self.layout.toRecords(learning_data_list)
        for file_id, positions in self._iterFiles(data_ids):
            file_path = dataFilePath(self.dir_path, file_id)
            if not file_path.exists():
                createDataFile(file_path, min(self.file_capacity, self.size - self.file_capacity * (file_id - 1)), self.layout)
            rows = data_ids[positions] % self.file_capacity
            with h5py.File(file_path, 'r+') as data_obj:
                self._checkFile(file_id, data_obj)
                dataset = data_obj['records']
                # 続いた行はまとめて書く
                for part in np.split(np.arange(len(rows)), np.flatnonzero(np.diff(rows) != 1) + 1):
                    dataset[rows[part[0]]:rows[part[-1]] + 1] = records[positions[part]]
        return

    def read(self, data_ids):
        """ID の順（重複あり）に並べた (件数, width) の配列を返す。"""
        unique_ids, inverse = np.unique(np.asarray(data_ids, dtype=np.int64), return_inverse=True)
        records = np.empty((len(unique_ids), self.layout.get('width')), dtype=np.float32)
        for file_id, positions in self._iterFiles(unique_ids):
            with h5py.File(dataFilePath(self.dir_path, file_id), 'r') as data_obj:
                self._checkFile(file_id, data_obj)
                records[positions] = data_obj['records'][unique_ids[positions] % self.file_capacity]
        return records[inverse]
