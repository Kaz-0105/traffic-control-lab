"""リプレイバッファの抽出（`PrioritySampler`，`SumTree`）のテスト。"""
import numpy as np
import pytest

from objects.controllers.drl.buffers.priority_sampler import (
    PrioritySampler, SamplingSettings, SumTree, stateFromPriorities,
)

NEW = dict(new_data='guaranteed', alpha=0.6, beta=0.4, epsilon=1e-3, initial_value=500, reset_type='draws', draws_ratio=5)


def make_sampler(size=1000, learned=0, td_errors=None, **overrides):
    sampler = PrioritySampler(size, SamplingSettings(**{**NEW, **overrides}))
    if learned:
        ids = np.arange(learned)
        sampler.add(ids)
        sampler.updatePriorities(ids, np.ones(learned) if td_errors is None else td_errors)
    return sampler


# ---- SumTree


@pytest.mark.parametrize('size', [1, 4, 5, 1000])
def test_tree_nodes_are_sums_of_children(size):
    tree = SumTree(size)
    tree.update(np.arange(size), np.arange(size) + 1.0)
    tree.update([0, size - 1], [10.0, 0.5])

    assert tree.total == pytest.approx(tree.leaves.sum())
    for node_id in range(tree.num_leaves - 1):
        assert tree.tree_array[node_id] == pytest.approx(tree.tree_array[2 * node_id + 1] + tree.tree_array[2 * node_id + 2])


def test_tree_find_returns_leaf_of_cumulative_sum():
    tree = SumTree(5)
    tree.update(np.arange(5), [1.0, 0.0, 2.0, 0.0, 1.0])

    assert tree.find([0.0, 0.99, 1.0, 2.99, 3.0, 3.99, 4.0]).tolist() == [0, 0, 2, 2, 4, 4, 4]


# ---- 新しいデータを必ず一度は使う


def test_new_data_is_sampled_exactly_once():
    sampler = make_sampler(learned=500)
    sampler.add(np.arange(500, 530))

    ids, _ = sampler.sample(100)

    assert len(ids) == 100 and ids.tolist() == sorted(ids)
    np.testing.assert_array_equal(np.bincount(ids, minlength=530)[500:530], 1)


def test_new_data_over_limit_is_carried_over_in_order():
    sampler = make_sampler(learned=500)
    sampler.add(np.arange(500, 580))

    first, _ = sampler.sample(100)
    assert first[first >= 500].tolist() == list(range(500, 550))
    sampler.updatePriorities(first, np.ones(100))

    second, _ = sampler.sample(100)
    assert set(range(550, 580)) <= set(second.tolist())


def test_data_not_trained_stays_unlearned():
    sampler = make_sampler()
    sampler.add(np.arange(11))
    ids, _ = sampler.sample(20)
    sampler.updatePriorities(ids[:8], np.ones(8))       # 端数の 3 件は学習に使わなかった

    assert list(sampler.unlearned) == [8, 9, 10]


def test_overwritten_data_leaves_queue_and_is_added_again():
    sampler = make_sampler(size=10)
    sampler.add(np.arange(10))
    sampler.add([0, 1])

    assert list(sampler.unlearned) == [2, 3, 4, 5, 6, 7, 8, 9, 0, 1]
    assert sampler.current_size == 10


def test_new_data_is_guaranteed_after_reset():
    sampler = make_sampler(size=5000, learned=4000)
    sampler.add(np.arange(4000, 4020))
    sampler.reset()

    ids, _ = sampler.sample(100)

    assert set(range(4000, 4020)) <= set(ids.tolist())
    assert sampler.tree.leaves[4000:4020].sum() == 0


def test_all_unlearned_data_can_fill_batch():
    sampler = make_sampler()
    sampler.add(np.arange(200))
    ids, weights = sampler.sample(100)
    assert ids.tolist() == list(range(100)) and weights.tolist() == [1.0] * 100


# ---- 優先度・重み


def test_frequency_follows_alpha():
    td_errors = np.repeat([0.1, 1.0, 4.0], 100)
    sampler = make_sampler(learned=300, td_errors=td_errors, reset_type='none')
    counts = np.zeros(300)
    for _ in range(400):
        ids, _ = sampler.sample(250)
        counts += np.bincount(ids, minlength=300)

    expected = (np.array([0.1, 1.0, 4.0]) + 1e-3) ** 0.6
    np.testing.assert_allclose(counts.reshape(3, 100).sum(axis=1) / counts.sum(), expected / expected.sum(), atol=0.01)


def test_stratified_sampling_bounds_counts():
    sampler = make_sampler(learned=100)
    ids, _ = sampler.sample(100)
    assert np.bincount(ids, minlength=100).max() <= 2     # 同じ優先度なら，ほぼ 1 回ずつ


def test_zero_error_data_can_be_sampled_only_with_epsilon():
    td_errors = np.array([0.0] * 50 + [1.0] * 50)
    for epsilon, expected in ((1e-1, True), (0.0, False)):
        sampler = make_sampler(learned=100, td_errors=td_errors, epsilon=epsilon, reset_type='none')
        drawn = np.concatenate([sampler.sample(100)[0] for _ in range(20)])
        assert (drawn < 50).any() == expected


def test_weights_correct_priority_within_measured_data():
    td_errors = np.repeat([1.0, 16.0], 50)
    sampler = make_sampler(learned=100, td_errors=td_errors, alpha=1.0, beta=0.5, epsilon=0.0)
    ids, weights = sampler.sample(100)
    assert weights.mean() == pytest.approx(1.0)
    assert weights[ids < 50].min() / weights[ids >= 50].max() == pytest.approx(4.0)


def test_unmeasured_data_does_not_shrink_or_grow_weights():
    sampler = make_sampler(learned=200)
    sampler.reset()
    sampler.updatePriorities(np.arange(100), np.ones(100))
    sampler.add(np.arange(200, 210))
    _, weights = sampler.sample(150)
    np.testing.assert_allclose(weights, 1.0)


# ---- リセット


def test_reset_every_draws_ratio_of_current_size():
    sampler = make_sampler(learned=200, draws_ratio=2)
    resets = []
    for _ in range(8):
        ids, _ = sampler.sample(100)
        resets.append(sampler.updatePriorities(ids, np.ones(100)))
    assert resets == [False, False, False, True] * 2


@pytest.mark.parametrize('reset_type', ['none', 'target', 'episode'])
def test_other_reset_types_do_not_reset_by_draws(reset_type):
    sampler = make_sampler(learned=100, reset_type=reset_type)
    for _ in range(10):
        ids, _ = sampler.sample(100)
        assert sampler.updatePriorities(ids, np.ones(100)) is False


def test_stats_compare_top_and_bottom():
    rng = np.random.default_rng(0)
    td_errors = np.abs(rng.normal(0, 1, 5000))
    sampler = make_sampler(size=5000, learned=5000, td_errors=td_errors, reset_type='none')
    assert sampler.getStats() is None
    for _ in range(100):
        sampler.sample(1000)

    priorities = np.sort((td_errors + 1e-3) ** 0.6)
    stats = sampler.getStats()
    assert stats['top_bottom_ratio'] == pytest.approx(priorities[-500:].mean() / priorities[:500].mean(), rel=0.1)
    assert stats['bottom_share'] == pytest.approx(priorities[:500].mean() / priorities.mean(), rel=0.1)


# ---- 以前の方法・保存


def test_initial_value_settings_reproduce_previous_sampling():
    """以前の実装（新しいデータと，リセット後の全データが initial_value，|TD 誤差| に比例，重みなし）。"""
    settings = SamplingSettings.fromPriorityInfo({'initial_value': 500, 'reset': {'type': 'target'}})
    sampler = PrioritySampler(8, settings)
    sampler.add(np.arange(4))
    assert sampler.tree.leaves.tolist() == [500.0] * 4 + [0.0] * 4
    sampler.updatePriorities([1, 2], [0.5, 0.0])
    assert sampler.tree.leaves.tolist() == [500.0, 0.5, 0.0, 500.0] + [0.0] * 4
    assert sampler.sample(4)[1].tolist() == [1.0] * 4
    sampler.reset()
    assert sampler.tree.leaves.tolist() == [500.0] * 4 + [0.0] * 4
    assert not sampler.unlearned


def test_state_round_trip():
    sampler = make_sampler(learned=500, td_errors=np.linspace(0, 3, 500))
    sampler.add(np.arange(500, 540))
    ids, _ = sampler.sample(60)
    sampler.updatePriorities(ids[:50], np.ones(50))

    restored = PrioritySampler(1000, sampler.settings)
    restored.setState(sampler.getState())

    np.testing.assert_allclose(restored.tree.tree_array, sampler.tree.tree_array)
    assert list(restored.unlearned) == list(sampler.unlearned)
    assert restored.draws_since_reset == sampler.draws_since_reset
    with pytest.raises(ValueError, match='size'):
        PrioritySampler(999, sampler.settings).setState(sampler.getState())


def test_state_can_continue_with_previous_settings():
    """切り戻し（docs/todo/drl-sampling-rollback.md）: 新しい抽出で保存した状態を，以前の抽出で続ける。"""
    sampler = make_sampler(size=8, learned=3, td_errors=[0.5, 1.0, 2.0])
    sampler.add([3, 4])
    previous = PrioritySampler(8, SamplingSettings(reset_type='target'))
    previous.setState(sampler.getState())
    assert previous.tree.leaves.tolist() == [0.5, 1.0, 2.0, 500.0, 500.0, 0, 0, 0]
    assert not previous.unlearned


def test_state_from_previous_priorities():
    state = stateFromPriorities(8, 4, np.array([500, 0.5, 2.0, 500, 0, 0, 0, 0], dtype=np.float32), 500)
    sampler = PrioritySampler(8, SamplingSettings(**{**NEW, 'alpha': 1.0, 'epsilon': 0.0}))
    sampler.setState(state)
    assert sampler.tree.leaves.tolist() == [500.0, 0.5, 2.0, 500.0, 0, 0, 0, 0]


@pytest.mark.parametrize('info', [
    {'new_data': 'x'}, {'reset': {'type': 'x'}}, {'max_new_ratio': 0}, {'initial_value': 0},
    {'reset': {'type': 'draws', 'draws_ratio': 0}},
])
def test_invalid_settings(info):
    with pytest.raises(ValueError):
        SamplingSettings.fromPriorityInfo(info)


def test_settings_from_config():
    settings = SamplingSettings.fromPriorityInfo({
        'new_data': 'guaranteed', 'alpha': 0.6, 'epsilon': '1e-3', 'reset': {'type': 'episode', 'episode': {'interval': 10}},
    })
    assert (settings.epsilon, settings.reset_type, settings.reset_interval) == (1e-3, 'episode', 10)
