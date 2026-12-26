"""学習データ（リプレイバッファの中身）のテスト用の値と，以前の形の保存先。"""
import json

import h5py
import numpy as np
import pandas as pd
import torch
import yaml

from tests.fakes.master_agent import TinyQNet

NUM_ROADS = 4
NUM_VEHICLES = 3
NUM_LANES_MAP = {1: 2, 2: 2, 3: 2, 4: 1}
MAX_NUM_FEATURES_MAP = {
    'vehicle': {3: 6, 4: 7, 5: 8},
    'lane': 5,
    'road': {3: 5, 4: 6, 5: 7},
    'downstream_road': {3: 6, 4: 7, 5: 8},
    'intersection': {3: 4, 4: 17, 5: 10},
}


def make_drl_info(size, file_capacity, downstream_enabled=None, priority=None):
    state = {'vehicle': {'number': NUM_VEHICLES}}
    if downstream_enabled is not None:
        state['downstream'] = {'enabled': downstream_enabled}
    return {
        'state': state,
        'framework': {'type': 'apex', 'apex': {'buffer': {
            'size': size, 'file_capacity': file_capacity,
            'priority': priority or {'new_data': 'guaranteed', 'alpha': 0.6, 'beta': 0.4, 'epsilon': 1e-3,
                                     'initial_value': 500, 'reset': {'type': 'none'}},
        }}},
        'training': {'threshold': 2, 'batch': {'size': 2, 'number': 2}},
    }


def make_roads_state(road_feature_name, offset):
    """道路・車線・車両の値に offset を足して，場所ごとに違う値にする。"""
    return {
        f"road_{road_id}": {
            'road': torch.full((1, MAX_NUM_FEATURES_MAP[road_feature_name][NUM_ROADS]), offset + road_id),
            'lanes': {
                f"lane_{lane_id}": {
                    'lane': torch.full((1, MAX_NUM_FEATURES_MAP['lane']), offset + 10 * road_id + lane_id),
                    'vehicles': torch.arange(NUM_VEHICLES * MAX_NUM_FEATURES_MAP['vehicle'][NUM_ROADS], dtype=torch.float32)
                    .reshape(1, NUM_VEHICLES, -1) + offset + 100 * road_id + lane_id,
                }
                for lane_id in range(1, NUM_LANES_MAP[road_id] + 1)
            },
        }
        for road_id in range(1, NUM_ROADS + 1)
    }


def make_learning_data(downstream=False, offset=0.0):
    def make_state(state_offset):
        state = {
            'intersection': torch.full((1, MAX_NUM_FEATURES_MAP['intersection'][NUM_ROADS]), state_offset),
            'roads': make_roads_state('road', state_offset),
        }
        if downstream:
            state['downstream_roads'] = make_roads_state('downstream_road', state_offset + 0.5)
        return state

    # action・報酬・終了は LocalAgent と同じく，テンソルではない値
    return {
        'state': make_state(offset), 'action': 3, 'cumulative_reward': 1.5 + offset,
        'next_state': make_state(offset + 1000), 'done_flg': 0,
    }


def write_old_config_dir(config_dir_path, count, size=10, file_capacity=4, priorities=None, episodes=3, with_buffer=True):
    """以前のコード（5d8693f75 の ApexBuffer・MasterAgent.save）と同じ形の config_* を作る。"""
    for name in ('model', 'optimizer', 'buffer', 'session'):
        (config_dir_path / name).mkdir(parents=True)
    (config_dir_path / 'config.yaml').write_text(yaml.dump(make_drl_info(size, file_capacity)), encoding='utf-8')

    model, target_model = TinyQNet(), TinyQNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model(torch.ones(1, 1)).sum().backward()
    optimizer.step()
    torch.save(model.state_dict(), config_dir_path / 'model' / 'q_net.pth')
    torch.save(target_model.state_dict(), config_dir_path / 'model' / 'target_q_net.pth')
    torch.save(optimizer.state_dict(), config_dir_path / 'optimizer' / 'optimizer.pth')

    data = [make_learning_data(offset=float(data_id)) for data_id in range(count)]
    if with_buffer:
        _write_old_buffer(config_dir_path / 'buffer', data, size, file_capacity, priorities)
    (config_dir_path / 'session' / 'session.json').write_text(json.dumps({
        'episode': episodes, 'target_network': {'update_count': 7},
        'buffer': {'new_data_count': 1, 'next_data_id': count % size, 'current_size': count},
    }), encoding='utf-8')
    for name in ('session', 'active_phases', 'epsilon_record'):
        pd.DataFrame({'episode': range(1, episodes + 1), 'value': np.linspace(0.1, 1, episodes)}).to_csv(
            config_dir_path / 'session' / f"{name}.csv", index=False)
    return data


def _write_old_buffer(buffer_dir_path, data, size, file_capacity, priorities):
    def flatten(value, path=''):
        if isinstance(value, dict):
            return {k: v for key, item in value.items() for k, v in flatten(item, f"{path}/{key}" if path else key).items()}
        value = value.numpy()[0] if isinstance(value, torch.Tensor) else np.array([value], dtype=np.float32)
        return {path: value}

    template = flatten(make_learning_data())
    for file_id in range(1, -(-size // file_capacity) + 1):
        capacity = min(file_capacity, size - file_capacity * (file_id - 1))
        with h5py.File(buffer_dir_path / f"data_{file_id}.h5", 'w') as data_obj:
            for path, value in template.items():
                data_obj.create_dataset(path, shape=(capacity, *value.shape), dtype=np.float32)
            for row, learning_data in enumerate(data[file_capacity * (file_id - 1):file_capacity * file_id]):
                for path, value in flatten(learning_data).items():
                    data_obj[path][row] = value

    num_leaves = 2 ** int(np.ceil(np.log2(size)))
    tree_array = np.zeros(2 * num_leaves - 1, dtype=np.float32)
    tree_array[num_leaves - 1:num_leaves - 1 + len(data)] = 500 if priorities is None else priorities
    for node_id in reversed(range(num_leaves - 1)):
        tree_array[node_id] = tree_array[2 * node_id + 1] + tree_array[2 * node_id + 2]
    with h5py.File(buffer_dir_path / 'tree.h5', 'w') as tree_obj:
        tree_obj.create_dataset('tree_array', data=tree_array)
