"""リプレイバッファからどのデータを学習に使うかを決める（docs/design/learning-data-storage.md）。

ファイルや学習には依存しない。本番の `ApexBuffer` と，抽出の偏りを計算する `training/sampling.py` の両方で使う。
"""
import math
from dataclasses import asdict, dataclass

import numpy as np

from libs.common import Common

NEW_DATA_TYPES = ('guaranteed', 'initial_value')
RESET_TYPES = ('draws', 'target', 'episode', 'none')


@dataclass(frozen=True)
class SamplingSettings:
    """抽出の設定（config.yaml の controller.drl.algorithm.apex.buffer.priority）。

    書かれていない項目は，項目がなかったころの抽出と同じになる値にする。
    """
    new_data: str = 'initial_value'
    max_new_ratio: float = 0.5
    alpha: float = 1.0
    beta: float = 0.0
    epsilon: float = 0.0
    initial_value: float = 500.0
    reset_type: str = 'none'
    draws_ratio: float = 5.0
    reset_interval: int | None = None

    def __post_init__(self):
        if self.new_data not in NEW_DATA_TYPES:
            raise ValueError(f"Not supported priority.new_data: {self.new_data} (choose from {', '.join(NEW_DATA_TYPES)})")
        if self.reset_type not in RESET_TYPES:
            raise ValueError(f"Not supported priority.reset.type: {self.reset_type} (choose from {', '.join(RESET_TYPES)})")
        if not 0 < self.max_new_ratio <= 1:
            raise ValueError(f"priority.max_new_ratio must be in (0, 1]: {self.max_new_ratio}")
        if self.reset_type == 'draws' and self.draws_ratio <= 0:
            raise ValueError(f"priority.reset.draws_ratio must be positive: {self.draws_ratio}")
        if self.initial_value <= 0:
            raise ValueError(f"priority.initial_value must be positive: {self.initial_value}")

    @classmethod
    def fromPriorityInfo(cls, priority_info):
        reset = priority_info.get('reset') or {}
        values = {key: priority_info[key] for key in ('new_data',) if key in priority_info}
        for key in ('max_new_ratio', 'alpha', 'beta', 'epsilon', 'initial_value'):
            if key in priority_info:
                values[key] = float(priority_info[key])     # YAML は 1e-3 を文字列として読む
        values['reset_type'] = reset.get('type') or 'none'
        if 'draws_ratio' in reset:
            values['draws_ratio'] = float(reset['draws_ratio'])
        if values['reset_type'] == 'episode':
            values['reset_interval'] = reset['episode']['interval']
        return cls(**values)

    def toDict(self):
        return asdict(self)


class SumTree(Common):
    """葉に優先度，親に子の和を持つ木。まとめて更新・抽出する。"""

    def __init__(self, size):
        super().__init__()
        self.size = size
        self.num_leaves = 2 ** math.ceil(math.log2(size))
        self.tree_array = np.zeros(2 * self.num_leaves - 1, dtype=np.float64)
        return

    @property
    def total(self):
        return self.tree_array[0]

    @property
    def leaves(self):
        return self.tree_array[self.num_leaves - 1:self.num_leaves - 1 + self.size]

    def update(self, data_ids, priorities):
        """同じ ID が複数あれば，後の値を使う。"""
        node_ids = np.asarray(data_ids, dtype=np.int64) + self.num_leaves - 1
        if len(node_ids) == 0:
            return
        self.tree_array[node_ids] = priorities
        # 差分を足すのではなく子の和を取り直すので，誤差がたまらない
        node_ids = np.unique(node_ids)
        while node_ids[0] != 0:
            node_ids = np.unique((node_ids - 1) // 2)
            self.tree_array[node_ids] = self.tree_array[2 * node_ids + 1] + self.tree_array[2 * node_ids + 2]
        return

    def find(self, values):
        """[0, total) の値ごとに，累積の優先度がその値を超える葉の ID を返す。優先度 0 の葉は返さない。"""
        values = np.array(values, dtype=np.float64)
        node_ids = np.zeros(len(values), dtype=np.int64)
        while len(node_ids) > 0 and node_ids[0] < self.num_leaves - 1:
            left_ids = 2 * node_ids + 1
            left_sums = self.tree_array[left_ids]
            # 右の子が 0 のときは，丸め誤差で値が左の和以上になっても左へ進む
            go_right = (values >= left_sums) & (self.tree_array[left_ids + 1] > 0)
            values = np.where(go_right, values - left_sums, values)
            node_ids = np.where(go_right, left_ids + 1, left_ids)
        return node_ids - (self.num_leaves - 1)


class PrioritySampler(Common):
    """優先度つきの抽出。データの中身は持たず，ID（0 〜 size - 1）だけを扱う。

    - new_data が guaranteed なら，新しいデータは未学習の列に入れ，1 回の抽出で 1 回ずつ必ず選ぶ（最大で抽出数の
      max_new_ratio）。学習に使われるまで列に残る。それ以外は優先度で選ぶ。
    - new_data が initial_value なら，新しいデータに優先度 initial_value を付ける（以前の方法）。
    - リセットすると，学習済みのデータの優先度を initial_value に戻す。
    """

    def __init__(self, size, settings):
        super().__init__()
        self.size = size
        self.settings = settings
        self.current_size = 0
        self.tree = SumTree(size)
        self.td_errors = np.full(size, np.nan, dtype=np.float64)    # 最後に学習したときの |TD 誤差|。nan はまだ測っていない
        self.unlearned = {}                                         # 未学習のデータの ID（古い順）
        self.draws_since_reset = 0
        self.draw_counts = np.zeros(size, dtype=np.int64)           # リセットしてから選ばれた回数
        self.last_stats = None
        return

    def _toPriorities(self, td_errors):
        return (np.abs(td_errors) + self.settings.epsilon) ** self.settings.alpha

    def add(self, data_ids):
        """新しいデータを加える。上書きされたデータの状態は捨てる。"""
        ids = np.asarray(data_ids, dtype=np.int64)
        if len(ids) == 0:
            return
        self.current_size = max(self.current_size, int(ids.max()) + 1)
        self.td_errors[ids] = np.nan
        self.draw_counts[ids] = 0
        if self.settings.new_data == 'guaranteed':
            self.tree.update(ids, 0.0)
            for data_id in ids.tolist():
                self.unlearned.pop(data_id, None)
                self.unlearned[data_id] = None
        else:
            self.tree.update(ids, self.settings.initial_value)
        return

    def sample(self, number):
        """(ID の昇順の配列, 損失の重み) を返す。データが number 件より少なければ全件を 1 回ずつ返す。"""
        if self.current_size < number:
            ids = np.arange(self.current_size)
            return ids, np.ones(len(ids))

        if self.settings.new_data == 'guaranteed':
            num_learned = self.current_size - len(self.unlearned)
            limit = number if num_learned == 0 else int(number * self.settings.max_new_ratio)
            new_ids = np.fromiter(self.unlearned, dtype=np.int64, count=len(self.unlearned))[:limit]
            number -= len(new_ids)
            if num_learned == 0:
                return np.sort(new_ids), np.ones(len(new_ids))
            # 優先度の合計を等分し，1 区間から 1 件ずつ選ぶ（層化抽出）
            values = (np.arange(number) + np.random.random(number)) * self.tree.total / number
        else:
            new_ids = np.empty(0, dtype=np.int64)
            values = np.random.random(number) * self.tree.total

        ids = self.tree.find(values)
        self.draws_since_reset += len(ids)
        np.add.at(self.draw_counts, ids, 1)

        all_ids = np.concatenate([new_ids, ids])
        weights = np.concatenate([np.ones(len(new_ids)), self._getWeights(ids)])
        order = np.argsort(all_ids, kind='stable')
        return all_ids[order], weights[order]

    def _getWeights(self, ids):
        """優先度で選んだ偏りを補正する重み（平均 1）。

        まだ測っていないデータ（リセットの後など）は互いに同じ確率で選ばれ，補正する偏りがないので 1 にする。
        測ったデータは，測ったデータの中での選ばれやすさから計算する。PER の論文は最大値で割るが，1 のデータと
        損失の大きさがずれるので，平均で割る（重みが大きいのは |TD 誤差| の小さいデータなので，勾配は大きくならない）。
        """
        weights = np.ones(len(ids))
        measured = ~np.isnan(self.td_errors[ids])
        if self.settings.beta == 0 or not measured.any():
            return weights
        # 件数と優先度の合計は全体に同じ倍率でかかり，平均で割ると消える
        raw_weights = self.tree.leaves[ids[measured]] ** (-self.settings.beta)
        weights[measured] = raw_weights / raw_weights.mean()
        return weights

    def updatePriorities(self, data_ids, td_errors):
        """学習に使ったデータの |TD 誤差| を受け取る。"""
        ids = np.asarray(data_ids, dtype=np.int64)
        td_errors = np.abs(np.asarray(td_errors, dtype=np.float64))
        self.td_errors[ids] = td_errors
        self.tree.update(ids, self._toPriorities(td_errors))
        for data_id in ids.tolist():
            self.unlearned.pop(data_id, None)

        if self.settings.reset_type == 'draws' and self.draws_since_reset >= self.settings.draws_ratio * self.current_size:
            self.reset()
            return True
        return False

    def reset(self):
        """学習済みのデータの優先度を initial_value に戻し，全体を測り直す。"""
        self.last_stats = self.getStats()
        learned = np.ones(self.current_size, dtype=bool)
        learned[np.fromiter(self.unlearned, dtype=np.int64, count=len(self.unlearned))] = False
        ids = np.flatnonzero(learned)
        self.td_errors[ids] = np.nan
        self.tree.update(ids, self.settings.initial_value)
        self.draws_since_reset = 0
        self.draw_counts[:] = 0
        return

    def getStats(self):
        """リセットしてからの抽出の偏り。|TD 誤差| の上位・下位 10% が選ばれた回数を比べる。"""
        measured_ids = np.flatnonzero(~np.isnan(self.td_errors[:self.current_size]))
        num_group = len(measured_ids) // 10
        if num_group == 0 or self.draws_since_reset == 0:
            return None
        order = measured_ids[np.argsort(self.td_errors[measured_ids], kind='stable')]
        average = self.draw_counts[:self.current_size].mean()
        bottom = self.draw_counts[order[:num_group]].mean()
        top = self.draw_counts[order[-num_group:]].mean()
        return {
            'top_bottom_ratio': float(top / bottom) if bottom > 0 else float('inf'),
            'bottom_share': float(bottom / average),
            'never_drawn_ratio': float((self.draw_counts[:self.current_size] == 0).mean()),
        }

    def getState(self):
        """保存用。優先度ではなく |TD 誤差| を持つので，α などを変えて再開できる。"""
        return {
            'current_size': self.current_size,
            'td_errors': self.td_errors.copy(),
            'unlearned': np.fromiter(self.unlearned, dtype=np.int64, count=len(self.unlearned)),
            'draws_since_reset': self.draws_since_reset,
            'draw_counts': self.draw_counts.copy(),
            'last_stats': self.last_stats,
        }

    def setState(self, state):
        if len(state['td_errors']) != self.size:
            raise ValueError(f"Buffer size mismatch: saved {len(state['td_errors'])}, current {self.size}")
        self.current_size = int(state['current_size'])
        self.td_errors = np.array(state['td_errors'], dtype=np.float64)
        self.draws_since_reset = int(state['draws_since_reset'])
        self.draw_counts = np.array(state['draw_counts'], dtype=np.int64)
        self.last_stats = state['last_stats']

        ids = np.arange(self.current_size)
        td_errors = self.td_errors[:self.current_size]
        priorities = np.where(np.isnan(td_errors), self.settings.initial_value, self._toPriorities(np.nan_to_num(td_errors)))
        self.unlearned = {}
        if self.settings.new_data == 'guaranteed':
            unlearned_ids = np.asarray(state['unlearned'], dtype=np.int64)
            self.unlearned = dict.fromkeys(unlearned_ids.tolist())
            priorities[unlearned_ids] = 0.0
        self.tree = SumTree(self.size)
        self.tree.update(ids, priorities)
        return


def stateFromPriorities(size, current_size, priorities, initial_value):
    """以前の保存（tree.h5 の優先度 = |TD 誤差|）を getState の形に直す。

    initial_value のままのデータは，未学習なのかリセットされただけなのか区別できないので，測り直すデータとして扱う。
    """
    td_errors = np.full(size, np.nan)
    values = np.asarray(priorities[:current_size], dtype=np.float64)
    td_errors[:current_size] = np.where(np.isclose(values, initial_value), np.nan, values)
    return {
        'current_size': current_size, 'td_errors': td_errors, 'unlearned': np.empty(0, dtype=np.int64),
        'draws_since_reset': 0, 'draw_counts': np.zeros(size, dtype=np.int64), 'last_stats': None,
    }
