"""どのコミット・設定で学習したかを，実行ごとに session/runs.csv と session/runs/<番号>.yaml に残す。"""
import csv
import shutil
import subprocess
from datetime import datetime

COLUMNS = ['run', 'start_episode', 'started_at', 'commit', 'uncommitted_changes']


def _git(root_dir_path, *args):
    try:
        result = subprocess.run(['git', *args], cwd=root_dir_path, capture_output=True, text=True, encoding='utf-8', timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def recordRun(session_dir_path, root_dir_path, start_episode):
    runs_path = session_dir_path / 'runs.csv'
    rows = []
    if runs_path.exists():
        with open(runs_path, encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
    run_id = len(rows) + 1

    # 学習の記録（config.yaml は training/ が書き換えるので，コードの変更だけを見る）
    changes = _git(root_dir_path, 'status', '--porcelain', '--untracked-files=no', '--', '.', ':!config/config.yaml')
    row = {
        'run': run_id, 'start_episode': start_episode, 'started_at': datetime.now().isoformat(timespec='seconds'),
        'commit': _git(root_dir_path, 'rev-parse', 'HEAD') or '',
        'uncommitted_changes': '' if changes is None else int(bool(changes)),
    }
    config_copy_path = session_dir_path / 'runs' / f"{run_id:03d}.yaml"
    config_copy_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root_dir_path / 'config' / 'config.yaml', config_copy_path)
    with open(runs_path, 'a', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if run_id == 1:
            writer.writeheader()
        writer.writerow(row)
    return row
