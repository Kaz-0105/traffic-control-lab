"""学習データの置き場（`RecordLayout`，`Dataset`，`ApexBuffer`）のテスト。"""
import h5py
import numpy as np
import pytest
import torch
from torch.utils.data.dataloader import default_collate

from objects.controllers.drl.buffers.apex_buffer import ApexBuffer
from tests.fakes.learning_data import (
    MAX_NUM_FEATURES_MAP, NUM_LANES_MAP, NUM_ROADS, make_drl_info, make_learning_data, write_old_config_dir,
)
from tests.fakes.stubs import StubConfig, StubObject


def make_buffer(dir_path, size=10, file_capacity=4, downstream_enabled=None, simulation_type='train', **kwargs):
    dir_path.mkdir(parents=True, exist_ok=True)
    config = StubConfig(
        drl_info=make_drl_info(size, file_capacity, downstream_enabled, **kwargs), max_num_features_map=MAX_NUM_FEATURES_MAP,
    )
    return ApexBuffer(StubObject(
        config=config, simulation_type=simulation_type, num_roads=NUM_ROADS, num_lanes_map=NUM_LANES_MAP,
        save_dir_path_map={'buffer': dir_path},
    ))


def assert_same(actual, expected):
    if isinstance(expected, dict):
        assert set(actual) == set(expected)
        for key in expected:
            assert_same(actual[key], expected[key])
    else:
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected.float(), rtol=0, atol=0)


def expected_batch(data):
    """以前の Dataset と default_collate で作っていたバッチと同じ形。"""
    def to_item(value):
        if isinstance(value, dict):
            return {key: to_item(item) for key, item in value.items()}
        return value[0] if isinstance(value, torch.Tensor) else torch.tensor([float(value)])
    return default_collate([to_item(item) for item in data])


@pytest.mark.parametrize('downstream_enabled', [None, False, True])
def test_round_trip(tmp_path, downstream_enabled):
    buffer = make_buffer(tmp_path, downstream_enabled=downstream_enabled)
    data = [make_learning_data(downstream=bool(downstream_enabled), offset=float(i)) for i in range(6)]
    buffer.add(data)

    ids = [5, 0, 3, 3, 4]       # ファイルをまたぐ・順がばらばら・重複あり
    batch = buffer.toBatch(buffer.dataset.read(ids))

    assert ('downstream_roads' in batch['state']) == bool(downstream_enabled)
    assert_same(batch, expected_batch([data[i] for i in ids]))


def test_ring_overwrites_oldest_data(tmp_path):
    buffer = make_buffer(tmp_path)
    buffer.add([make_learning_data(offset=float(i)) for i in range(8)])
    buffer.add([make_learning_data(offset=float(i)) for i in range(8, 13)])

    rewards = buffer.toBatch(buffer.dataset.read(np.arange(10)))['cumulative_reward'][:, 0] - 1.5
    assert rewards.tolist() == [10, 11, 12, 3, 4, 5, 6, 7, 8, 9]
    assert (buffer.current_size, buffer.next_data_id, buffer.new_data_count) == (10, 3, 13)


def test_files_are_created_only_when_needed(tmp_path):
    buffer = make_buffer(tmp_path)
    assert list(tmp_path.iterdir()) == []
    buffer.add([make_learning_data()])
    assert [path.name for path in tmp_path.iterdir()] == ['data_1.h5']


def test_test_simulation_keeps_no_data(tmp_path):
    buffer = make_buffer(tmp_path, simulation_type='test')
    buffer.add([make_learning_data()])
    assert list(tmp_path.iterdir()) == [] and buffer.current_size == 0


def test_last_file_is_smaller(tmp_path):
    buffer = make_buffer(tmp_path)
    buffer.add([make_learning_data()] * 10)
    with h5py.File(tmp_path / 'data_3.h5', 'r') as data_obj:
        assert data_obj['records'].shape[0] == 2


def test_sample_returns_records_of_ids(tmp_path):
    buffer = make_buffer(tmp_path)
    buffer.add([make_learning_data(offset=float(i)) for i in range(6)])
    ids, records, weights = buffer.sample()
    assert len(ids) == len(records) == len(weights) == 4
    np.testing.assert_allclose(buffer.toBatch(records)['cumulative_reward'][:, 0], ids + 1.5)


def test_different_layout_is_error(tmp_path):
    make_buffer(tmp_path).add([make_learning_data()])
    buffer = make_buffer(tmp_path, downstream_enabled=True)
    with pytest.raises(ValueError, match='今の設定と違います'):
        buffer.add([make_learning_data(downstream=True)])


def test_old_format_is_error(tmp_path):
    write_old_config_dir(tmp_path / 'config_1', count=4)
    with pytest.raises(ValueError, match='convert'):
        make_buffer(tmp_path / 'config_1' / 'buffer').add([make_learning_data()])


def test_reset_every_episode_interval(tmp_path):
    priority = {'initial_value': 500, 'reset': {'type': 'episode', 'episode': {'interval': 2}}}
    buffer = make_buffer(tmp_path, priority=priority)
    buffer.add([make_learning_data()] * 4)
    buffer.updatePriorities(np.arange(4), np.ones(4))
    buffer.startEpisode(3)
    assert buffer.sampler.tree.total == pytest.approx(4)
    buffer.startEpisode(4)
    assert buffer.sampler.tree.total == pytest.approx(2000)
