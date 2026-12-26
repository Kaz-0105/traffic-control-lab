"""DRL の学習計画を扱うコマンド。

    uv run python -m training show   <計画>            展開したブロックの表と，config.yaml との違い・誤りを出す
    uv run python -m training run    <計画> [<計画> ...] [--config-dir simulator_1/config_1]
                                                      計画を順に実行する（数日かかる。切り離して起動する）
    uv run python -m training status <計画> [--json]   進み具合と元の学習曲線との比較
    uv run python -m training trial  <計画> [--seconds 200]
                                                      最初のブロックを 1 エピソードだけ短く回して動くか確かめる（作ったものは消す）
    uv run python -m training plot   <計画> [--out <png>]  学習曲線を元の曲線と重ねて描く
    uv run python -m training sampling [--size 20000 200000] [--alpha 0.6 1.0] [--draws-ratio 0 2 5 10] [--checkpoint <config_*>]
                                                      リプレイバッファの抽出の偏りを計算する（既定は config.yaml の設定）
    uv run python -m training stop [--backend sumo]    いま実行中のブロックが終わったら止める

計画に backend: sumo と書くと SUMO で学習し，記録と保存先を data/sumo/drl/ の下に置く。

<計画> は config/training/ のファイル名（拡張子なし）かパス。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

from config.config import BACKENDS
from training.plan import Plan, PlanError, diffOverrides, loadPlan, validatePlan
from training.runner import (
    TrainingError, configPath, drlDirText, planDir, requestStop, runPlan, runTrial, summarize,
)

ROOT = Path(__file__).resolve().parents[1]


def resolvePlan(name: str) -> Plan:
    path = Path(name)
    if not path.exists():
        path = ROOT / 'config' / 'training' / f'{name}.yaml'
    if not path.exists():
        raise SystemExit(f'学習計画が見つからない: {name}')
    try:
        return loadPlan(path)
    except PlanError as error:
        raise SystemExit(f'学習計画の誤り（{path}）: {error}')


def readBase() -> dict:
    path = configPath(ROOT)
    backup = path.with_name(path.name + '.training-backup')
    with (backup if backup.exists() else path).open('r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def fmt(value) -> str:
    return '-' if value is None else f'{value:.1f}' if isinstance(value, float) else str(value)


def cmdShow(args) -> int:
    plan = resolvePlan(args.plan)
    base = readBase()
    errors = validatePlan(plan, ROOT, base)
    print(f'# 学習計画 {plan.name}（{plan.source}）')
    if plan.description:
        print(plan.description.strip())
    print(f'\nシミュレーター: {plan.backend}（記録と保存先: {drlDirText(ROOT, plan.backend)}/）')
    print(f'\n全 {len(plan.blocks)} ブロック，{plan.total_episodes} エピソード。1 ブロック = 1 回の main.py の実行\n')
    print('| ブロック | セット | エピソード | レイアウト | 右左折率 | 流入 | 時間 [s] | 終わったらコピー |')
    print('| --- | --- | --- | --- | --- | --- | --- | --- |')
    default_duration = plan.overrides.get('simulation.duration_seconds', base['simulation']['duration_seconds'])
    for b in plan.blocks:
        duration = b.duration_seconds if b.duration_seconds is not None else default_duration
        print(f'| {b.index} | {b.set_name} | {b.start}–{b.end} | {b.layout} | {b.turn_ratio} | {b.inflow} | {duration} | {"○" if b.snapshot_after else ""} |')

    if not errors:
        diff = diffOverrides(base, plan)
        same = len(plan.overrides) - len(diff)
        print(f'\n## overrides（config.yaml と違う値 {len(diff)} 件，同じ値 {same} 件）\n')
        if diff:
            print('| キー | config.yaml | 計画 |')
            print('| --- | --- | --- |')
            for key, current, value in diff:
                print(f'| {key} | {current} | {value} |')
    if plan.reference:
        print(f'\n比べる学習曲線: {plan.reference}')
    if errors:
        print('\n## 誤り\n')
        for e in errors:
            print(f'- {e}')
        return 1
    print('\n誤りなし')
    return 0


def cmdRun(args) -> int:
    plans = [resolvePlan(p) for p in args.plans]
    if args.config_dir and len(plans) > 1:
        raise SystemExit('--config-dir は計画を 1 つだけ渡すときに使う')
    base = readBase()
    for plan in plans:
        errors = validatePlan(plan, ROOT, base)
        if errors:
            raise SystemExit(f'学習計画 {plan.name} に誤りがある:\n' + '\n'.join(f'- {e}' for e in errors))
    for plan in plans:
        try:
            state = runPlan(plan, ROOT, config_dir=args.config_dir, pid=os.getpid())
        except TrainingError as error:
            print(f'計画 {plan.name} が失敗した: {error}', file=sys.stderr)
            return 1
        if state['status'] != 'finished':
            return 0
    return 0


def cmdStatus(args) -> int:
    plan = resolvePlan(args.plan)
    s = summarize(plan, ROOT)
    if args.json:
        print(json.dumps(s, ensure_ascii=False, indent=2, default=str))
        return 0
    print(f'# {s["plan"]}: {s["status"]}  {s["done"]}/{s["total"]} エピソード'
          f'（ブロック {fmt(s["current_block"])}/{s["blocks_total"]}）')
    if s['message']:
        print(s['message'])
    print(f'保存先: {s["drl_dir"]}/{s["config_dir"]}（{s["backend"]}）  最終更新: {fmt(s["last_update"])}  '
          f'プロセス: {({True: "動いている", False: "ない", None: "-"})[s["process_alive"]]}')
    if s['sec_per_episode']:
        print(f'1 エピソード {s["sec_per_episode"] / 60:.1f} 分，終わる見込み {fmt(s["eta"])}')
    print('\n## 気になる点\n')
    print('\n'.join(f'- {a}' for a in s['alerts']) or '- なし')
    print('\n## ブロックごとの平均（今回 / 元）\n')
    print('| ブロック | エピソード | レイアウト | 流入 | 件数 | 報酬 | 元の報酬 | 待ち行列長 | 元の待ち行列長 |')
    print('| --- | --- | --- | --- | --- | --- | --- | --- | --- |')
    for r in s['blocks']:
        cur, ref = r['current'] or {}, r['reference'] or {}
        if not cur and not args.all:
            continue
        print(f'| {r["block"]} | {r["episodes"]} | {r["layout"]} | {r["inflow"]} | {cur.get("n", 0)} | '
              f'{fmt(cur.get("reward"))} | {fmt(ref.get("reward"))} | {fmt(cur.get("queue"))} | {fmt(ref.get("queue"))} |')
    if s['recent']:
        print('\n## 直近のエピソード\n')
        for row in s['recent']:
            print('- ' + ', '.join(f'{k}={fmt(v)}' for k, v in row.items()))
    return 0


def cmdTrial(args) -> int:
    plan = resolvePlan(args.plan)
    errors = validatePlan(plan, ROOT, readBase())
    if errors:
        raise SystemExit('学習計画に誤りがある:\n' + '\n'.join(f'- {e}' for e in errors))
    b = plan.blocks[0]
    print(f'試運転: {b.layout} × {b.turn_ratio} × {b.inflow}，1 エピソード，{args.seconds} 秒', flush=True)
    try:
        result = runTrial(plan, ROOT, args.seconds)
    except TrainingError as error:
        print(f'試運転できない: {error}', file=sys.stderr)
        return 1
    print(f'{"成功" if result["ok"] else "失敗"}（終了コード {result["exit_code"]}，'
          f'できたエピソード {result["episodes"]}）。ログ: {result["log"]}')
    print('試運転で作った学習の保存先は消した')
    return 0 if result['ok'] else 1


def cmdPlot(args) -> int:
    from training.plot import plotCurves
    plan = resolvePlan(args.plan)
    out = Path(args.out) if args.out else planDir(ROOT, plan) / 'curve.png'
    print(plotCurves(plan, ROOT, out, window=args.window))
    return 0


def cmdStop(args) -> int:
    paths = requestStop(ROOT, args.backend)
    print(f'止める指示を書いた: {", ".join(str(p) for p in paths)}。実行中のブロックが終わったところで止まる')
    return 0


def cmdSampling(args) -> int:
    import numpy as np
    from objects.controllers.drl.buffers.priority_sampler import SamplingSettings
    from training.sampling import SamplingCase, expandSettings, formatTable, loadTdErrors, makeTdErrors, previousSettings, simulateAll

    drl = readBase()['controller']['drl']
    apex, batch = drl['algorithm']['apex'], drl['learning']['batch']
    base = SamplingSettings.fromPriorityInfo(apex['buffer']['priority'])
    target_steps = max(1, round(apex['target_network']['update_interval'] / (batch['number'] * drl['learning']['epoch'])))
    batch_total = batch['number'] * batch['size']

    rng = np.random.default_rng(args.seed)
    source = f'{args.distribution}（大きさ {args.scale:g}）'
    measured = None
    if args.checkpoint:
        try:
            measured = loadTdErrors(Path(args.checkpoint))
        except ValueError as error:
            raise SystemExit(str(error))
        source = f'{args.checkpoint} で測った {len(measured):,} 件（中央値 {np.median(measured):.3g}，90% 点 {np.quantile(measured, 0.9):.3g}）'

    jobs = []
    for size in args.size or ([len(measured)] if measured is not None else [20000, apex['buffer']['size']]):
        if measured is None:
            td_errors = makeTdErrors(args.distribution, size, args.scale, np.random.default_rng(args.seed))
        else:
            td_errors = measured if size == len(measured) else rng.choice(measured, size)
        for settings in [previousSettings(base), *expandSettings(base, args.alpha, args.draws_ratio)]:
            case = SamplingCase(settings, size, batch_total, args.new, target_steps)
            jobs.append((case, td_errors))
    results = simulateAll(jobs, seed=args.seed, workers=args.workers)
    print(f'1 回の学習で {batch_total:,} 件を抽出，新しいデータ {args.new} 件，ターゲットの更新は学習 {target_steps} 回ごと。'
          f'|TD 誤差| は {source} で固定\n')
    print(formatTable([(case, result) for (case, _), result in zip(jobs, results)]))
    return 0


def main(argv=None) -> int:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(prog='python -m training', description='DRL の学習計画を扱う')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('show'); p.add_argument('plan'); p.set_defaults(func=cmdShow)
    p = sub.add_parser('run'); p.add_argument('plans', nargs='+'); p.add_argument('--config-dir'); p.set_defaults(func=cmdRun)
    p = sub.add_parser('status'); p.add_argument('plan'); p.add_argument('--json', action='store_true')
    p.add_argument('--all', action='store_true', help='まだ始まっていないブロックも出す'); p.set_defaults(func=cmdStatus)
    p = sub.add_parser('trial'); p.add_argument('plan'); p.add_argument('--seconds', type=int, default=200)
    p.set_defaults(func=cmdTrial)
    p = sub.add_parser('plot'); p.add_argument('plan'); p.add_argument('--out'); p.add_argument('--window', type=int, default=5)
    p.set_defaults(func=cmdPlot)
    p = sub.add_parser('stop'); p.add_argument('--backend', choices=BACKENDS,
                                               help='どの backend の学習を止めるか（既定: 実行中の計画があるもの）')
    p.set_defaults(func=cmdStop)
    p = sub.add_parser('sampling')
    p.add_argument('--size', type=int, nargs='+', help='バッファの件数（既定: 20000 と config.yaml の上限）')
    p.add_argument('--alpha', type=float, nargs='+')
    p.add_argument('--draws-ratio', type=float, nargs='+', help='リセットの間隔（抽出数 ÷ 件数）。0 はリセットなし')
    p.add_argument('--checkpoint', help='学習した保存先（data/drl/simulator_*/config_*）。測った |TD 誤差| を使う')
    p.add_argument('--workers', type=int, default=4, help='同時に計算するプロセスの数')
    p.add_argument('--new', type=int, default=56, help='1 回の学習の間に増えるデータの件数')
    p.add_argument('--distribution', choices=('normal', 'lognormal'), default='normal', help='|TD 誤差| の分布の仮定')
    p.add_argument('--scale', type=float, default=1.0, help='|TD 誤差| の大きさの仮定')
    p.add_argument('--seed', type=int, default=0)
    p.set_defaults(func=cmdSampling)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
