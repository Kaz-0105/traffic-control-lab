"""抽出の偏りを計算するツールのテスト。"""
import numpy as np
import pytest

from objects.controllers.drl.buffers.priority_sampler import SamplingSettings
from training import __main__ as cli
from training.sampling import SamplingCase, expandSettings, makeTdErrors, previousSettings, simulate

NEW = SamplingSettings(new_data='guaranteed', alpha=0.6, beta=0.4, epsilon=1e-3, reset_type='draws', draws_ratio=5)


def run(settings, size=20000, new_per_step=6, batch_total=256):
    # 20 万件・2,560 件・56 件をおよそ 1/10 にしたもの
    case = SamplingCase(settings, size, batch_total, new_per_step, target_steps=50)
    return simulate(case, makeTdErrors('normal', size, 1.0, np.random.default_rng(0)))


def test_new_settings_guarantee_new_data_and_keep_bottom():
    result = run(NEW)
    assert result['new_used'] == 1.0
    assert result['reset_steps'] == 391
    assert result['top_bottom_ratio'] == pytest.approx(4.5, abs=1.0)
    assert result['bottom_share'] > 1 / 3
    assert result['never_drawn'] < 0.001


def test_previous_settings_lose_priority_with_many_data():
    result = run(previousSettings(NEW))
    assert result['new_used'] < 0.1
    assert result['top_bottom_ratio'] == pytest.approx(1.0, abs=0.1)


def test_without_reset_uses_all_priorities():
    result = run(expandSettings(NEW, [1.0], [0])[0])
    assert result['reset_steps'] is None
    assert result['top_bottom_ratio'] > 20


def test_simulate_does_not_change_global_random_state():
    np.random.seed(1); expected = np.random.random()
    np.random.seed(1); run(NEW, size=500)
    assert np.random.random() == expected


def test_command_prints_table(capsys):
    assert cli.main(['sampling', '--size', '3000', '--alpha', '0.6', '1.0', '--draws-ratio', '0', '5']) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith('| 3,000')]
    assert len(lines) == 5      # 以前の方法 + 2 × 2


def test_command_uses_measured_errors_of_checkpoint(tmp_path, capsys):
    from objects.controllers.drl.checkpoint import saveCheckpoint
    td_errors = np.concatenate([np.linspace(0.1, 2.0, 400), np.full(100, np.nan)])
    saveCheckpoint(tmp_path, {'buffer': {'sampler': {'td_errors': td_errors}}, 'session': {}})
    assert cli.main(['sampling', '--checkpoint', str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert '400 件' in out and out.count('| 400 |') == 2
    with pytest.raises(SystemExit, match='学習データがない'):
        cli.main(['sampling', '--checkpoint', str(tmp_path / 'none')])
