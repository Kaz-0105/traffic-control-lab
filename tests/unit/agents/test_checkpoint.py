"""学習の状態の保存・読み込みと，エピソード間の引き継ぎのテスト。"""
import subprocess

import pandas as pd
import pytest
import torch

from libs.common import Common
from objects.controllers.drl import checkpoint
from objects.controllers.drl.master_agents import checkSaveDirsUnique
from objects.controllers.drl.run_record import recordRun
from tests.fakes.learning_data import make_learning_data, write_old_config_dir
from tests.fakes.master_agent import make_master_agent
from tests.fakes.stubs import StubObject
from tests.unit.buffers.test_dataset import make_buffer


def make_agent(config_dir_path, shared_resources=None, simulation_id=1, **overrides):
    """保存と読み込みだけに使う MasterAgent（コンストラクタの _loadSavedData の直前の状態）。"""
    session_dir_path = config_dir_path / 'session'
    session_dir_path.mkdir(parents=True, exist_ok=True)
    (config_dir_path / 'config').mkdir(exist_ok=True)
    (config_dir_path / 'config' / 'config.yaml').write_text('a: 1\n', encoding='utf-8')
    return make_master_agent(make_buffer(config_dir_path / 'buffer'), 2, 2, **{**dict(
        config_dir_path=config_dir_path, save_dir_path_map={'session': session_dir_path},
        network=StubObject(root_dir_path=config_dir_path), shared_resources=shared_resources or Common(),
        simulation_id=simulation_id, episode=1, session_df=None, active_phases_df=None, epsilon_record_df=None,
        test_checkpoint='latest', checkpoint_interval=2,
    ), **overrides})


def run_episode(agent):
    """1 エピソード分の変化（データの追加・重みの変化・記録の 1 行）をつけて保存する。"""
    agent.buffer.add([make_learning_data(offset=float(agent.episode))] * 3)
    with torch.no_grad():
        agent.model.linear.bias += 1.0
    agent.update_count += 5
    for name in checkpoint.SESSION_FILE_NAMES:
        row = pd.DataFrame({'episode': [agent.episode], 'value': [0.1 * agent.episode]})
        df = agent.get(f"{name}_df")
        agent.set(f"{name}_df", row if df is None else pd.concat([df, row], ignore_index=True))
    agent.save()


def assert_same_state(actual, expected):
    assert actual.model.linear.bias.tolist() == expected.model.linear.bias.tolist()
    assert actual.target_model.linear.bias.tolist() == expected.target_model.linear.bias.tolist()
    assert actual.update_count == expected.update_count
    pd.testing.assert_frame_equal(actual.session_df, expected.session_df)
    for name in ('new_data_count', 'next_data_id', 'current_size'):
        assert getattr(actual.buffer, name) == getattr(expected.buffer, name)
    assert list(actual.buffer.sampler.unlearned) == list(expected.buffer.sampler.unlearned)


def test_resume_from_disk(tmp_path):
    agent = make_agent(tmp_path)
    agent._loadSavedData()
    run_episode(agent)

    resumed = make_agent(tmp_path)
    resumed._loadSavedData()

    assert_same_state(resumed, agent)
    assert resumed.episode == 2


def test_interrupted_save_keeps_previous_state(tmp_path, monkeypatch):
    agent = make_agent(tmp_path)
    agent._loadSavedData()
    run_episode(agent)
    bias = agent.model.linear.bias.tolist()

    def fail(value, f):
        f.write(b'broken')
        raise OSError('disk full')
    monkeypatch.setattr(checkpoint.torch, 'save', fail)
    agent.episode = 2
    with pytest.raises(OSError):
        run_episode(agent)
    monkeypatch.undo()

    resumed = make_agent(tmp_path)
    resumed._loadSavedData()
    assert resumed.model.linear.bias.tolist() == bias and resumed.episode == 2


def test_derived_files_are_rebuilt_after_crash(tmp_path, monkeypatch):
    agent = make_agent(tmp_path)
    agent._loadSavedData()
    run_episode(agent)
    agent.episode = 2
    monkeypatch.setattr(checkpoint, 'writeDerivedFiles', lambda *args: (_ for _ in ()).throw(KeyboardInterrupt))
    with pytest.raises(KeyboardInterrupt):
        run_episode(agent)      # latest.pth だけ書いて落ちた
    monkeypatch.undo()
    assert len(pd.read_csv(tmp_path / 'session' / 'session.csv')) == 1

    resumed = make_agent(tmp_path)
    resumed._loadSavedData()

    assert resumed.episode == 3
    assert len(pd.read_csv(tmp_path / 'session' / 'session.csv')) == 2
    assert checkpoint.loadTestModel(tmp_path, 'latest')['linear.bias'].tolist() == agent.model.linear.bias.tolist()


def test_history_and_test_checkpoint(tmp_path):
    agent = make_agent(tmp_path)
    agent._loadSavedData()
    biases = {}
    for episode in (1, 2, 3, 4):
        agent.episode = episode
        run_episode(agent)
        biases[episode] = agent.model.linear.bias.tolist()

    assert sorted(path.name for path in (tmp_path / 'model' / 'history').iterdir()) == ['ep0002.pth', 'ep0004.pth']
    for test_checkpoint, episode in (('latest', 4), (2, 2)):
        tester = make_agent(tmp_path, simulation_type='test', test_checkpoint=test_checkpoint)
        tester._loadSavedData()
        assert tester.model.linear.bias.tolist() == biases[episode]
    with pytest.raises(ValueError, match=r'\[2, 4\]'):
        make_agent(tmp_path, simulation_type='test', test_checkpoint=3)._loadSavedData()


def test_test_uses_old_model_without_conversion(tmp_path):
    write_old_config_dir(tmp_path / 'c', count=4)
    tester = make_agent(tmp_path / 'c', simulation_type='test')
    tester._loadSavedData()
    saved = torch.load(tmp_path / 'c' / 'model' / 'q_net.pth')
    assert tester.model.linear.bias.tolist() == saved['linear.bias'].tolist()


def test_training_on_old_data_asks_for_conversion(tmp_path):
    write_old_config_dir(tmp_path / 'c', count=4)
    with pytest.raises(ValueError, match='convert'):
        make_agent(tmp_path / 'c')._loadSavedData()


def test_carryover_is_separated_by_save_dir(tmp_path):
    """交差点の形が 2 種類あるとき，2 エピソード目で互いのモデルとバッファが入れ替わらない。"""
    shared_resources = Common()
    agents = {name: make_agent(tmp_path / name, shared_resources) for name in ('a', 'b')}
    for name, agent in agents.items():
        agent._loadSavedData()
        with torch.no_grad():
            agent.model.linear.bias += {'a': 10.0, 'b': 20.0}[name]
        if name == 'b':
            agent.buffer.add([make_learning_data()])
        run_episode(agent)

    for name, agent in agents.items():
        following = make_agent(tmp_path / name, shared_resources, simulation_id=2)
        following._loadSavedData()
        assert following.model is agent.model and following.optimizer is agent.optimizer
        assert_same_state(following, agent)
        assert following.episode == 2


def test_same_save_dir_is_error(tmp_path):
    checkSaveDirsUnique([tmp_path / 'a', tmp_path / 'b'])
    with pytest.raises(ValueError, match='config_1'):
        checkSaveDirsUnique([tmp_path / 'config_1', tmp_path / 'config_1'])


def test_run_record(tmp_path):
    root, session = tmp_path / 'root', tmp_path / 'session'
    (root / 'config').mkdir(parents=True)
    session.mkdir()
    (root / 'config' / 'config.yaml').write_text('a: 1\n', encoding='utf-8')
    (root / 'code.py').write_text('x = 1\n', encoding='utf-8')
    git = ['git', '-c', 'user.name=t', '-c', 'user.email=t@example.com']
    for command in (['git', 'init', '-q'], [*git, 'add', '.'], [*git, 'commit', '-qm', 'x']):
        subprocess.run(command, cwd=root, check=True, capture_output=True)

    (root / 'config' / 'config.yaml').write_text('a: 2\n', encoding='utf-8')     # 学習計画による書き換えは数えない
    recordRun(session, root, 1)
    (root / 'code.py').write_text('x = 2\n', encoding='utf-8')
    recordRun(session, root, 11)

    runs = pd.read_csv(session / 'runs.csv')
    assert runs['run'].tolist() == [1, 2] and runs['start_episode'].tolist() == [1, 11]
    assert runs['uncommitted_changes'].tolist() == [0, 1] and runs['commit'].str.len().tolist() == [40, 40]
    assert (session / 'runs' / '001.yaml').read_text(encoding='utf-8') == 'a: 2\n'
