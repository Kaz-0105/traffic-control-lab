"""コンストラクタを通さない `MasterAgent`（Network・レイアウトなしで `train` を動かすためのもの）。"""
import torch

from libs.torch_module import ExtendedModule
from objects.controllers.drl.master_agents import MasterAgent


class TinyQNet(ExtendedModule):
    """状態 1 個 → 行動 2 個の Q 値を出すだけのネットワーク。"""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 2)

    def forward(self, state):
        return self.linear(state)

    def showInfo(self, type):
        return


def make_master_agent(buffer, batch_size, num_batches, **overrides):
    agent = MasterAgent.__new__(MasterAgent)
    model, target_model = TinyQNet(), TinyQNet()
    attributes = dict(
        id=1, simulation_type='train', buffer=buffer, device='cpu',
        batch_size=batch_size, num_batches=num_batches, num_epochs=1, td_steps=1, gamma=0.8, norm_clip=1.0,
        update_count=0, update_interval=1000, reset_flg=False,
        model=model, target_model=target_model,
        optimizer=torch.optim.Adam(model.parameters(), lr=0.0), criterion=torch.nn.MSELoss(),
    )
    for name, value in {**attributes, **overrides}.items():
        agent.set(name, value)
    return agent


def make_transition(reward):
    """終端の 1 件。学習率 0 なら |TD 誤差| = |Q(0, 行動 1) - reward| になる。"""
    return {
        'state': torch.zeros(1), 'next_state': torch.zeros(1), 'action': torch.tensor([1.0]),
        'cumulative_reward': torch.tensor([float(reward)]), 'done_flg': torch.tensor([1.0]),
    }
