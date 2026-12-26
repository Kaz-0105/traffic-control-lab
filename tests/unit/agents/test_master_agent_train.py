"""`MasterAgent.train` が，学習に使ったデータだけに正しい優先度を返すことのテスト。"""
import numpy as np
import pytest
import torch
from torch.utils.data.dataloader import default_collate

from tests.fakes.master_agent import make_master_agent, make_transition
from tests.fakes.stubs import StubObject


class RecordingBuffer(StubObject):
    def __init__(self, count):
        super().__init__(change_flg=True)
        self.count = count
        self.priorities = {}

    def sample(self, number):
        ids = np.arange(self.count)
        return ids, ids.astype(np.float32).reshape(-1, 1), np.ones(self.count)

    def toBatch(self, records):
        return default_collate([make_transition(10 * record[0]) for record in records])

    def updatePriorities(self, data_ids, td_errors):
        assert len(data_ids) == len(td_errors)
        self.priorities = dict(zip(data_ids.tolist(), td_errors.tolist()))

    def reset(self, name):
        return


@pytest.mark.parametrize('count', [8, 11])
def test_priorities_belong_to_trained_data(count):
    # 1 バッチ 4 件。11 件なら 3 件は端数で学習に使われない
    buffer = RecordingBuffer(count)
    agent = make_master_agent(buffer, batch_size=4, num_batches=5)
    q_value = agent.model.linear.bias[0].item()

    agent.train()

    assert len(buffer.priorities) == 8
    for data_id, priority in buffer.priorities.items():
        assert priority == pytest.approx(abs(q_value - 10 * data_id), abs=1e-4)


def test_loss_is_weighted():
    """重みが 0 のデータは勾配に影響しない。"""
    class WeightedBuffer(RecordingBuffer):
        def sample(self, number):
            ids, records, _ = super().sample(number)
            return ids, records, np.where(ids == 0, 1.0, 0.0)

    agent = make_master_agent(WeightedBuffer(4), batch_size=4, num_batches=1, norm_clip=1e9)
    agent.model.linear.bias.data.fill_(1.0)
    agent.train()
    # 報酬 0 のデータだけが効く: d/dq (q - 0)^2 / 4 = 2q / 4
    torch.testing.assert_close(agent.model.linear.bias.grad, torch.tensor([0.5, 0.0]))
