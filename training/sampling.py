"""リプレイバッファの抽出の偏りを，本番と同じ `PrioritySampler` を回して計算する（docs/design/learning-data-storage.md）。

データごとの |TD 誤差| は固定する（学習で変わっていく効果は含まない）。設定どうしを比べるためのもの。
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from objects.controllers.drl.buffers.priority_sampler import PrioritySampler, SamplingSettings

DISTRIBUTIONS = ('normal', 'lognormal')
NO_RESET_DRAWS_RATIO = 10       # リセットがないとき，抽出数が件数の何倍になるまで回すか


@dataclass(frozen=True)
class SamplingCase:
    settings: SamplingSettings
    size: int                   # バッファにあるデータの件数
    batch_total: int            # 1 回の学習で抽出する件数（batch.number × batch.size）
    new_per_step: int           # 1 回の学習の間に増えるデータの件数
    target_steps: int           # ターゲットネットワークの更新の間隔（学習の回数）

    @property
    def reset_steps(self) -> int | None:
        """リセットの間隔（学習の回数）。リセットしない・エピソードごとなら None。"""
        if self.settings.reset_type == 'target':
            return self.target_steps
        if self.settings.reset_type == 'draws':
            return max(1, math.ceil(self.settings.draws_ratio * self.size / self.batch_total))
        return None


def makeTdErrors(distribution: str, size: int, scale: float, rng: np.random.Generator) -> np.ndarray:
    if distribution == 'normal':
        return np.abs(rng.normal(0, scale, size))
    if distribution == 'lognormal':
        return scale * rng.lognormal(-0.7, 1.2, size)
    raise ValueError(f'分布は {", ".join(DISTRIBUTIONS)} から選ぶ: {distribution}')


def loadTdErrors(config_dir_path) -> np.ndarray:
    """学習した保存先（config_*）の，最後に測った |TD 誤差|。まだ測っていないデータは除く。"""
    from objects.controllers.drl.checkpoint import loadCheckpoint
    state = loadCheckpoint(config_dir_path)
    if state is None:
        raise ValueError(f'学習データがない: {config_dir_path}')
    td_errors = state['buffer']['sampler']['td_errors']
    td_errors = td_errors[~np.isnan(td_errors)]
    if len(td_errors) == 0:
        raise ValueError(f'|TD 誤差| を測ったデータがない: {config_dir_path}')
    return td_errors


def simulate(case: SamplingCase, td_errors: np.ndarray, cycles: int = 2, seed: int = 0) -> dict:
    """リセットの周期 cycles 回分を回し，抽出の偏りを返す。"""
    if len(td_errors) != case.size:
        raise ValueError(f'|TD 誤差| の件数 {len(td_errors)} がバッファの件数 {case.size} と違う')
    random_state = np.random.get_state()
    np.random.seed(seed)
    try:
        return _simulate(case, td_errors, cycles)
    finally:
        np.random.set_state(random_state)


def _simulate(case, td_errors, cycles):
    size = case.size
    sampler = PrioritySampler(size, case.settings)
    all_ids = np.arange(size)
    sampler.add(all_ids)
    sampler.updatePriorities(all_ids, td_errors)
    if case.reset_steps is None:
        steps = math.ceil(NO_RESET_DRAWS_RATIO * size / case.batch_total)
    else:
        sampler.reset()         # 周期の始まりから測る
        steps = case.reset_steps * cycles

    counts = np.zeros(size, dtype=np.int64)
    new_used, duplicated, next_id = [], [], 0
    for step in range(1, steps + 1):
        new_ids = (next_id + np.arange(case.new_per_step)) % size
        next_id = (next_id + case.new_per_step) % size
        sampler.add(new_ids)

        ids, _ = sampler.sample(case.batch_total)
        unique_ids = np.unique(ids)
        if case.new_per_step:
            new_used.append(np.isin(new_ids, unique_ids).mean())
        duplicated.append(1 - len(unique_ids) / len(ids))
        counts += np.bincount(ids[~np.isin(ids, new_ids)], minlength=size)

        sampler.updatePriorities(unique_ids, td_errors[unique_ids])
        if case.settings.reset_type == 'target' and step % case.target_steps == 0:
            sampler.reset()

    order, group = np.argsort(td_errors, kind='stable'), max(1, size // 10)
    top, bottom = counts[order[-group:]].mean(), counts[order[:group]].mean()
    return {
        'steps': steps,
        'reset_steps': case.reset_steps,
        'new_used': float(np.mean(new_used)) if new_used else None,
        'duplicated': float(np.mean(duplicated)),
        'top_bottom_ratio': float(top / bottom) if bottom > 0 else math.inf,
        'bottom_share': float(bottom / counts.mean()),
        'never_drawn': float((counts == 0).mean()),
    }


def simulateAll(jobs, seed: int = 0, workers: int = 4) -> list[dict]:
    """jobs: [(SamplingCase, |TD 誤差|)]。件数の合計が大きいときだけプロセスを分ける。"""
    if workers <= 1 or sum(case.size for case, _ in jobs) < 100_000:
        return [simulate(case, td_errors, seed=seed) for case, td_errors in jobs]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as executor:
        futures = [executor.submit(simulate, case, td_errors, 2, seed) for case, td_errors in jobs]
        return [future.result() for future in futures]


def previousSettings(settings: SamplingSettings) -> SamplingSettings:
    """以前の抽出（新しいデータは initial_value，ターゲットの更新ごとにリセット）。比べるときの基準。"""
    return SamplingSettings(initial_value=settings.initial_value, reset_type='target')


def expandSettings(base: SamplingSettings, alphas, draws_ratios) -> list[SamplingSettings]:
    """alpha × draws_ratio の組み合わせ。draws_ratio 0 はリセットなし。指定がなければ base の値を使う。"""
    result = []
    for alpha in alphas or [base.alpha]:
        for ratio in draws_ratios if draws_ratios is not None else [None]:
            if ratio is None:
                result.append(replace(base, alpha=alpha))
            elif ratio == 0:
                result.append(replace(base, alpha=alpha, reset_type='none'))
            else:
                result.append(replace(base, alpha=alpha, reset_type='draws', draws_ratio=ratio))
    return result


def describe(settings: SamplingSettings) -> str:
    reset = {
        'draws': f'抽出数が件数の {settings.draws_ratio:g} 倍', 'target': 'ターゲットの更新', 'episode': 'エピソード', 'none': 'なし',
    }[settings.reset_type]
    return f'{settings.new_data} | {settings.alpha:g} | {reset}'


def formatTable(rows) -> str:
    """rows: [(SamplingCase, simulate の結果)]"""
    lines = [
        '| 件数 | 新しいデータ | α | リセット | 間隔（学習の回数） | 新しいデータが直後に使われる | 重複 | 上位/下位 10% の回数 | 下位 10%（平均比） | 一度も使われない | 回した回数 |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |',
    ]
    for case, r in rows:
        interval = '-' if r['reset_steps'] is None else r['reset_steps']
        new_used = '-' if r['new_used'] is None else f'{r["new_used"]:.0%}'
        lines.append(
            f'| {case.size:,} | {describe(case.settings)} | {interval} | {new_used} | {r["duplicated"]:.0%} | '
            f'{r["top_bottom_ratio"]:.1f} | {r["bottom_share"]:.2f} | {r["never_drawn"]:.1%} | {r["steps"]} |')
    return '\n'.join(lines)
