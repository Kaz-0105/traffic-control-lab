"""学習データ 1 件（入れ子の辞書）と，float32 の 1 行の変換（docs/design/learning-data-storage.md）。"""
import json

import numpy as np
import torch

from libs.common import Common


class RecordLayout(Common):
    """項目のパス（例: state/roads/road_1/road）と形の一覧。パスの順に 1 行へ並べる。"""

    def __init__(self, shape_map):
        super().__init__()
        self.fields = []
        self.width = 0
        for path in sorted(shape_map):
            shape = tuple(int(length) for length in shape_map[path])
            size = int(np.prod(shape))
            self.fields.append((path, shape, slice(self.width, self.width + size)))
            self.width += size
        return

    @classmethod
    def fromNetwork(cls, num_roads, num_lanes_map, num_vehicles, num_features_map, roads_feature_name_map):
        """道路網の形から作る。roads_feature_name_map: {道路の集まりのキー: 道路の特徴量の数のキー}"""
        shape_map = {'action': (1,), 'cumulative_reward': (1,), 'done_flg': (1,)}
        for state_type in ('state', 'next_state'):
            shape_map[f"{state_type}/intersection"] = (num_features_map['intersection'][num_roads],)
            for roads_name, road_feature_name in roads_feature_name_map.items():
                for road_id in range(1, num_roads + 1):
                    road_path = f"{state_type}/{roads_name}/road_{road_id}"
                    shape_map[f"{road_path}/road"] = (num_features_map[road_feature_name][num_roads],)
                    for lane_id in range(1, num_lanes_map[road_id] + 1):
                        lane_path = f"{road_path}/lanes/lane_{lane_id}"
                        shape_map[f"{lane_path}/lane"] = (num_features_map['lane'],)
                        shape_map[f"{lane_path}/vehicles"] = (num_vehicles, num_features_map['vehicle'][num_roads])
        return cls(shape_map)

    def toJson(self):
        return json.dumps({path: list(shape) for path, shape, _ in self.fields})

    @classmethod
    def fromJson(cls, text):
        return cls(json.loads(text))

    def toRecords(self, learning_data_list):
        """学習データのリスト → (件数, width) の配列"""
        records = np.empty((len(learning_data_list), self.width), dtype=np.float32)
        for record, learning_data in zip(records, learning_data_list):
            for path, shape, columns in self.fields:
                value = learning_data
                for key in path.split('/'):
                    value = value[key]
                if isinstance(value, torch.Tensor):
                    value = value.detach().cpu().numpy()
                value = np.asarray(value, dtype=np.float32).reshape(-1)
                if len(value) != columns.stop - columns.start:
                    raise ValueError(f"Shape mismatch: {path} expects {shape}, got {len(value)} values")
                record[columns] = value
        return records

    def toBatch(self, records):
        """(件数, width) の配列 → 学習データと同じ形の辞書（各項目は先頭が件数のテンソル）"""
        tensor = torch.from_numpy(np.ascontiguousarray(records, dtype=np.float32))
        batch = {}
        for path, shape, columns in self.fields:
            *parents, name = path.split('/')
            node = batch
            for key in parents:
                node = node.setdefault(key, {})
            node[name] = tensor[:, columns].reshape(len(records), *shape)
        return batch
