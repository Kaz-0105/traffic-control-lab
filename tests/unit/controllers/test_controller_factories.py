"""制御器の入れ物（LocalAgents / MpcControllers）と ProtoQNet の作り方。

呼び出し元のクラス名では分けず，入口（クラスメソッド・引数）で分ける。
クラス名の違うスタブを渡しても作れることを確かめる。
"""
from objects.controllers.drl.local_agents import LocalAgents
from objects.controllers.mpc.mpc_controllers import MpcControllers
from objects.controllers.drl.neural_networks.apex.proto_q_net import ProtoQNet
from tests.fakes.stubs import StubObject
from tests.fakes.vissim_com import InlineExecutor
from tests.unit.neural_networks.test_proto_q_net import make_agent


def test_local_agents_for_master_agent_is_empty_container():
    master_agent = StubObject(config=object(), executor=InlineExecutor(), shared_resources=object(), simulation_id=3)

    local_agents = LocalAgents.forMasterAgent(master_agent)

    assert local_agents.master_agent is master_agent
    assert local_agents.config is master_agent.config
    assert local_agents.executor is master_agent.executor
    assert local_agents.shared_resources is master_agent.shared_resources
    assert local_agents.count() == 0
    assert not local_agents.has('network')
    assert local_agents.simulation_id == 3


def test_mpc_controllers_for_bc_buffer_is_empty_container():
    bc_buffer = StubObject(config=object(), executor=InlineExecutor())

    mpc_controllers = MpcControllers.forBcBuffer(bc_buffer)

    assert mpc_controllers.bc_buffer is bc_buffer
    assert mpc_controllers.config is bc_buffer.config
    assert mpc_controllers.executor is bc_buffer.executor
    assert mpc_controllers.count() == 0
    assert not mpc_controllers.has('network')


def test_mpc_controllers_from_network_builds_controllers(monkeypatch):
    """Network から作るときは，network を持たせてから設定の読み込みと交差点ごとの MPC の作成をする。"""
    calls = []
    monkeypatch.setattr(MpcControllers, '_initProps', lambda self: calls.append(('_initProps', self.network)))
    monkeypatch.setattr(MpcControllers, '_initElements', lambda self: calls.append(('_initElements', self.network)))
    network = StubObject(config=object(), executor=InlineExecutor())

    mpc_controllers = MpcControllers.fromNetwork(network)

    assert mpc_controllers.network is network
    assert not mpc_controllers.has('bc_buffer')
    assert calls == [('_initProps', network), ('_initElements', network)]


def test_local_agents_from_network_builds_agents(monkeypatch):
    calls = []
    monkeypatch.setattr(LocalAgents, '_initProps', lambda self: calls.append(('_initProps', self.network, self.device)))
    monkeypatch.setattr(LocalAgents, '_initElements', lambda self: calls.append(('_initElements', self.network, self.device)))
    network = StubObject(config=object(), executor=InlineExecutor(), shared_resources=object())

    local_agents = LocalAgents.fromNetwork(network, device='cpu')

    assert local_agents.network is network
    assert local_agents.device == 'cpu'
    assert not local_agents.has('master_agent')
    assert calls == [('_initProps', network, 'cpu'), ('_initElements', network, 'cpu')]


def test_proto_q_net_for_master_agent(device):
    master_agent = make_agent(device)

    net = ProtoQNet(master_agent)

    assert net.master_agent is master_agent
    assert not net.has('local_agent')
    assert net.config is master_agent.config
    assert net.device == master_agent.device


def test_proto_q_net_for_local_agent_uses_its_config_and_device(device):
    master_agent = make_agent(device)
    local_agent = StubObject(config=master_agent.config, device=device, master_agent=master_agent)

    net = ProtoQNet(master_agent, local_agent=local_agent, requires_grad=False)

    assert net.master_agent is master_agent
    assert net.local_agent is local_agent
    assert net.config is local_agent.config
    assert all(not param.requires_grad for param in net.parameters())
