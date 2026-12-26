"""以前の形の学習データを変換するツールのテスト。"""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from objects.controllers.drl import checkpoint, convert
from tests.fakes.learning_data import write_old_config_dir
from tests.unit.agents.test_checkpoint import make_agent, run_episode
from tests.unit.buffers.test_dataset import assert_same, expected_batch


def snapshot_files(root):
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob('*') if path.is_file()}


def assert_converted(config_dir_path, data, old_files):
    # 元のファイルは legacy/ か元の場所に，変わらずに残る
    files = snapshot_files(config_dir_path)
    for name, content in old_files.items():
        assert content in (files.get(f"legacy/{name}"), files.get(name)), name
    assert not (config_dir_path / convert.WORK_DIR_NAME).exists()

    agent = make_agent(config_dir_path)
    agent._loadSavedData()
    old = torch.load(config_dir_path / 'legacy' / 'model' / 'target_q_net.pth')
    assert agent.target_model.linear.bias.tolist() == old['linear.bias'].tolist()
    assert agent.optimizer.state_dict()['state'][0]['step'] == 1
    assert agent.episode == 4 and agent.update_count == 7
    assert (agent.buffer.current_size, agent.buffer.next_data_id, agent.buffer.new_data_count) == (len(data), len(data) % 10, 1)
    assert_same(agent.buffer.toBatch(agent.buffer.dataset.read(np.arange(len(data)))), expected_batch(data))
    return agent


@pytest.mark.parametrize('count', [6, 10])
def test_convert_keeps_values_and_can_continue_training(tmp_path, count):
    path = tmp_path / 'simulator_1' / 'config_1'
    priorities = np.array([500.0, 0.25] + [1.0] * (count - 2))
    data = write_old_config_dir(path, count, priorities=priorities)
    old_files = snapshot_files(path)

    assert convert.convertAll(tmp_path) == [path]

    agent = assert_converted(path, data, old_files)
    td_errors = agent.buffer.sampler.td_errors
    assert np.isnan(td_errors[0]) and td_errors[1:count].tolist() == priorities[1:].tolist()
    assert agent.buffer.sampler.tree.leaves[:2].tolist() == pytest.approx([500.0, 0.251 ** 0.6])

    run_episode(agent)
    assert len(pd.read_csv(path / 'session' / 'session.csv')) == 4


def test_dry_run_changes_nothing(tmp_path, capsys):
    write_old_config_dir(tmp_path / 'simulator_1' / 'config_1', 6)
    before = snapshot_files(tmp_path)
    convert.convertAll(tmp_path, dry_run=True)
    assert snapshot_files(tmp_path) == before
    assert 'simulator_1/config_1: 変換する' in capsys.readouterr().out


def test_second_run_changes_nothing(tmp_path):
    write_old_config_dir(tmp_path / 'simulator_1' / 'config_1', 6)
    convert.convertAll(tmp_path)
    before = snapshot_files(tmp_path)
    assert convert.convertAll(tmp_path) == []
    assert snapshot_files(tmp_path) == before


def test_snapshots_are_converted_and_empty_dirs_are_skipped(tmp_path):
    snapshot = tmp_path / '_snapshots' / 'plan' / 'ep120'
    write_old_config_dir(snapshot, 6)
    (tmp_path / 'simulator_1' / 'config_9' / 'model').mkdir(parents=True)
    assert convert.convertAll(tmp_path) == [snapshot]


def test_directory_without_buffer_is_converted(tmp_path):
    path = tmp_path / 'simulator_1' / 'config_1'
    write_old_config_dir(path, 6, with_buffer=False)
    convert.convertAll(tmp_path)
    agent = make_agent(path)
    agent._loadSavedData()
    assert agent.buffer.current_size == 0 and agent.episode == 4


@pytest.mark.parametrize('stop_at', range(6))
def test_interrupted_swap_continues(tmp_path, monkeypatch, stop_at):
    """入れ替えのどの段階で止まっても，もう一度実行すれば終わる。"""
    path = tmp_path / 'simulator_1' / 'config_1'
    data = write_old_config_dir(path, 6)
    old_files = snapshot_files(path)

    count = 0
    original = type(path).rename

    def rename(self, target):
        nonlocal count
        if count == stop_at:
            raise KeyboardInterrupt
        count += 1
        return original(self, target)
    monkeypatch.setattr(type(path), 'rename', rename)
    with pytest.raises(KeyboardInterrupt):
        convert.convertAll(tmp_path)
    monkeypatch.undo()

    convert.convertAll(tmp_path)
    assert_converted(path, data, old_files)


def test_wrong_values_stop_before_swap(tmp_path, monkeypatch):
    path = tmp_path / 'simulator_1' / 'config_1'
    write_old_config_dir(path, 6)
    old_files = snapshot_files(path)
    monkeypatch.setattr(convert, 'stateFromPriorities', lambda *args: {'broken': np.array([1.0])})
    monkeypatch.setattr(checkpoint, '_toArrays', lambda value: {'sampler': {'broken': np.array([2.0])}})
    with pytest.raises(convert.ConversionError):
        convert.convertAll(tmp_path)
    files = snapshot_files(path)
    assert all(files[name] == content for name, content in old_files.items())


def test_command_refuses_while_training(tmp_path, capsys):
    state = tmp_path / 'data' / 'drl' / '_training' / 'p' / 'state.json'
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({'status': 'running'}), encoding='utf-8')
    assert convert.main(['--root', str(tmp_path)]) == 1
    state.write_text(json.dumps({'status': 'finished'}), encoding='utf-8')
    assert convert.main(['--root', str(tmp_path)]) == 0
