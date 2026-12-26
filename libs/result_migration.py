"""過去の結果を，古いレイアウト名から新しい名前と右左折率の段に移す（docs/design/layout-demand-split.md）。

    uv run python -m libs.result_migration            # 移す予定を表示する（何も変えない）
    uv run python -m libs.result_migration --apply    # 移す

やること（古い名前と新しい名前の対応は layout/renames.yaml）:

- data/performance_metrics/<古い名前>/<流入>/ を <新しい名前>/<右左折率>/<流入>/ に移す。
  移す先に同じ流入がすでにあるときは simulator_* ごとに移し，同じ simulator_* があれば移さずに知らせる。
- data/drl/**/session/session.csv の layout の列を新しい名前にし，turn_ratio の列を足す
  （--session-file で，ほかの場所の session.csv も移せる）。
- data/sumo/ の下も同じように扱う。
- 対応表にない名前は移さずに知らせる。移したことは data/result_migration.log に追記する。

何度実行してもよい（移し終えたもの・turn_ratio の列がある session.csv は飛ばす）。

data/performance_metrics は .gitignore にあるが，以前にコミットした結果は git で管理されている。
--git を付けると，git で管理されているものは git mv で移す（移した先でも管理を続ける）。
移したあとは git status で確かめ，exp のコミットにする。
学習やシミュレーションの実行中には使わない（実行中の結果の置き場が変わるため）。
"""
import argparse
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from libs.layout import loadLayoutRenames

ROOT_DIR_PATH = Path(__file__).resolve().parents[1]
SIMULATOR_PATTERN = re.compile(r'simulator_\d+')
LOG_FILE_NAME = 'result_migration.log'


@dataclass(frozen=True)
class Action:
    kind: str        # move / session / conflict / unknown
    source: Path
    target: Path = None
    detail: str = ''
    renames: tuple = ()  # session のとき: ((古い名前, 新しい名前, 右左折率), ...)

    def describe(self, base: Path = None) -> str:
        def show(path):
            if path is None:
                return ''
            try:
                return path.relative_to(base).as_posix() if base else path.as_posix()
            except ValueError:
                return path.as_posix()

        if self.kind == 'move':
            return f'移す    {show(self.source)} -> {show(self.target)}'
        if self.kind == 'session':
            return f'書き換え {show(self.source)}: {self.detail}'
        if self.kind == 'conflict':
            return f'移さない {show(self.source)}: {self.detail}'
        return f'不明    {show(self.source)}: {self.detail}'


def _simulatorDirs(path: Path) -> list[Path]:
    return sorted(p for p in path.iterdir() if p.is_dir() and SIMULATOR_PATTERN.fullmatch(p.name)) if path.is_dir() else []


def _planMetrics(metrics_root: Path, renames: dict) -> list[Action]:
    actions = []
    layout_dirs = sorted(p for p in metrics_root.iterdir() if p.is_dir()) if metrics_root.is_dir() else []
    for layout_dir in layout_dirs:
        for inflow_dir in sorted(p for p in layout_dir.iterdir() if p.is_dir()):
            # simulator_* を直接持つのが古い形（<レイアウト>/<流入>/）。新しい形（<レイアウト>/<右左折率>/<流入>/）は飛ばす
            simulator_dirs = _simulatorDirs(inflow_dir)
            if not simulator_dirs:
                continue
            rename = renames.get(layout_dir.name)
            if rename is None:
                actions.append(Action('unknown', inflow_dir, detail=f'レイアウト {layout_dir.name} は renames.yaml にない'))
                continue
            target_dir = metrics_root / rename['layout'] / rename['turn_ratio'] / inflow_dir.name
            if not target_dir.exists():
                actions.append(Action('move', inflow_dir, target_dir))
                continue
            for simulator_dir in simulator_dirs:
                target = target_dir / simulator_dir.name
                if target.exists():
                    actions.append(Action('conflict', simulator_dir, target, detail=f'移す先に {target.name} がすでにある'))
                else:
                    actions.append(Action('move', simulator_dir, target))
    return actions


def _planSession(path: Path, renames: dict) -> list[Action]:
    columns = pd.read_csv(path, nrows=0).columns
    if 'layout' not in columns or 'turn_ratio' in columns:
        return []
    layouts = pd.read_csv(path, usecols=['layout'])['layout'].astype(str)
    unknown = sorted(set(layouts) - set(renames))
    if unknown:
        return [Action('unknown', path, detail=f"renames.yaml にないレイアウトがある: {', '.join(unknown)}")]
    used = tuple((old, renames[old]['layout'], renames[old]['turn_ratio']) for old in sorted(set(layouts)))
    detail = '; '.join(f'{old} -> {layout} + {turn_ratio}' for old, layout, turn_ratio in used)
    return [Action('session', path, detail=detail, renames=used)]


def planMigration(data_dir: Path, renames: dict, session_files=()) -> list[Action]:
    """data_dir（data/ や data/sumo/）の下で移すものの一覧。何も変えない。"""
    data_dir = Path(data_dir)
    actions = _planMetrics(data_dir / 'performance_metrics', renames)
    drl_dir = data_dir / 'drl'
    session_paths = sorted(drl_dir.rglob('session.csv')) if drl_dir.is_dir() else []
    for path in [*session_paths, *map(Path, session_files)]:
        actions += _planSession(path, renames)
    return actions


def _rewriteSession(path: Path, renames: tuple) -> None:
    layouts = {old: layout for old, layout, _ in renames}
    turn_ratios = {old: turn_ratio for old, _, turn_ratio in renames}
    df = pd.read_csv(path)
    old = df['layout'].astype(str)
    df['layout'] = old.map(layouts)
    turn_ratio = old.map(turn_ratios)
    position = list(df.columns).index('inflow') + 1 if 'inflow' in df.columns else len(df.columns)
    df.insert(position, 'turn_ratio', turn_ratio)
    df.to_csv(path, index=False)


def _removeEmptyParents(path: Path, stop: Path) -> None:
    for parent in path.parents:
        if parent == stop or stop not in parent.parents:
            return
        if any(parent.iterdir()):
            return
        parent.rmdir()


def _isTrackedByGit(path: Path) -> bool:
    """path（ファイルかディレクトリ）の下に git で管理されているファイルがあるか。"""
    cwd = path if path.is_dir() else path.parent
    result = subprocess.run(['git', 'ls-files', '--', str(path)], cwd=cwd, capture_output=True, text=True)
    return result.returncode == 0 and result.stdout.strip() != ''


def _move(source: Path, target: Path, use_git: bool) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if use_git and _isTrackedByGit(source):
        # ディレクトリごと移る（git で管理していないファイルも一緒に移る）
        subprocess.run(['git', 'mv', str(source), str(target)], cwd=source.parent, check=True, capture_output=True, text=True)
    else:
        shutil.move(str(source), str(target))


def applyMigration(actions: list[Action], log_path: Path, use_git: bool = False) -> None:
    """planMigration の予定どおりに移し，log_path に追記する。conflict・unknown は記録するだけ。

    use_git: git で管理されているものは git mv で移し，書き換えた session.csv は git add する。
    """
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, 'a', encoding='utf-8') as log:
        log.write(f'# {datetime.now().isoformat(timespec="seconds")}\n')
        for action in actions:
            if action.kind == 'move':
                _move(action.source, action.target, use_git)
                metrics_root = next(p for p in action.source.parents if p.name == 'performance_metrics')
                _removeEmptyParents(action.source, metrics_root)
            elif action.kind == 'session':
                _rewriteSession(action.source, action.renames)
                if use_git and _isTrackedByGit(action.source):
                    subprocess.run(['git', 'add', '--', str(action.source)], cwd=action.source.parent, check=True,
                                   capture_output=True, text=True)
            log.write(action.describe() + '\n')
    return


def main(argv=None) -> list[Action]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--apply', action='store_true', help='移す（付けなければ予定を表示するだけ）')
    parser.add_argument('--data-dir', action='append', type=Path,
                        help='結果の置き場（何度でも書ける。既定: data/ と data/sumo/）')
    parser.add_argument('--layout-root', type=Path, default=ROOT_DIR_PATH / 'layout', help='renames.yaml のある layout/')
    parser.add_argument('--git', action='store_true', help='git で管理されている結果は git mv で移す')
    parser.add_argument('--session-file', action='append', type=Path, default=[],
                        help='ほかの場所の session.csv も移す（何度でも書ける）')
    args = parser.parse_args(argv)

    renames = loadLayoutRenames(args.layout_root)
    if not renames:
        raise SystemExit(f'{args.layout_root / "renames.yaml"} がないか空です')
    data_dirs = args.data_dir or [ROOT_DIR_PATH / 'data', ROOT_DIR_PATH / 'data' / 'sumo']

    actions = []
    for index, data_dir in enumerate(data_dirs):
        actions += planMigration(data_dir, renames, args.session_file if index == 0 else ())

    counts = {kind: sum(action.kind == kind for action in actions) for kind in ('move', 'session', 'conflict', 'unknown')}
    for action in actions:
        print(action.describe(ROOT_DIR_PATH))
    print(f"移す {counts['move']}，書き換え {counts['session']}，移さない {counts['conflict']}，不明 {counts['unknown']}")

    if args.apply and actions:
        log_path = data_dirs[0] / LOG_FILE_NAME
        applyMigration(actions, log_path, use_git=args.git)
        print(f'移しました（記録: {log_path}）')
    elif actions:
        print('移すときは --apply を付けて実行してください')
    else:
        print('移すものはありません')
    return actions


if __name__ == '__main__':
    main()
