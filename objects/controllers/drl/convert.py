"""以前の形の DRL の学習データを，今の形に変換する（docs/design/learning-data-storage.md）。

    uv run python -m objects.controllers.drl.convert --dry-run          何を変換するかだけ表示する
    uv run python -m objects.controllers.drl.convert                    変換する
    uv run python -m objects.controllers.drl.convert --backend sumo     SUMO の学習データ（data/sumo/drl）

対象は simulator_*/config_* と _snapshots/<計画>/ep*。一時ディレクトリに作り，元の値と一致することを確かめてから
入れ替える。元のファイルは legacy/ に移して残す（消さない）。途中で止まったら，もう一度実行すれば続きから進む。
"""
import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

from config.config import BACKENDS, dataDirPath
from objects.controllers.drl import checkpoint
from objects.controllers.drl.buffers.apex_buffer import createDataFile, dataFilePath
from objects.controllers.drl.buffers.priority_sampler import stateFromPriorities
from objects.controllers.drl.buffers.record_layout import RecordLayout

ROOT_DIR_PATH = Path(__file__).resolve().parents[3]
WORK_DIR_NAME = '_converting'
READY_FILE_NAME = 'READY'
CHUNK_ROWS = 2000


class ConversionError(Exception):
    pass


def findConfigDirs(drl_dir_path):
    patterns = ('simulator_*/config_*', '_snapshots/*/ep*')
    return sorted(path for pattern in patterns for path in drl_dir_path.glob(pattern) if path.is_dir())


def getStatus(config_dir_path):
    """converted: 今の形，old: 以前の形，interrupted: 入れ替えの途中，empty: 学習データがない"""
    if (config_dir_path / WORK_DIR_NAME / READY_FILE_NAME).exists():
        return 'interrupted'
    if checkpoint.checkpointPath(config_dir_path).exists():
        return 'converted'
    if checkpoint.modelPath(config_dir_path).exists():
        return 'old'
    return 'empty'


def _readSessionInfo(config_dir_path):
    path = config_dir_path / 'session' / 'session.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def _readOldFields(data_obj):
    shape_map = {}
    data_obj.visititems(lambda path, item: shape_map.update({path: item.shape[1:]}) if isinstance(item, h5py.Dataset) else None)
    return RecordLayout(shape_map)


def _readOldRows(data_obj, layout, rows):
    return np.concatenate([data_obj[path][rows].reshape(rows.stop - rows.start, -1) for path, _, _ in layout.get('fields')], axis=1)


def _convertBuffer(source_dir_path, target_dir_path, current_size, size, file_capacity):
    """data_*.h5 を 1 件 1 行に直し，書いたファイルを読み直して元の値と比べる。"""
    target_dir_path.mkdir(parents=True)
    for file_id in range(1, math.ceil(current_size / file_capacity) + 1):
        first_id = (file_id - 1) * file_capacity
        capacity = min(file_capacity, size - first_id)
        num_rows = min(capacity, current_size - first_id)
        with h5py.File(dataFilePath(source_dir_path, file_id), 'r') as source:
            layout = _readOldFields(source)
            target_path = dataFilePath(target_dir_path, file_id)
            createDataFile(target_path, capacity, layout)
            chunks = [slice(start, min(start + CHUNK_ROWS, num_rows)) for start in range(0, num_rows, CHUNK_ROWS)]
            with h5py.File(target_path, 'r+') as target:
                for rows in chunks:
                    target['records'][rows] = _readOldRows(source, layout, rows)
            with h5py.File(target_path, 'r') as target:
                for rows in chunks:
                    if not np.array_equal(target['records'][rows], _readOldRows(source, layout, rows), equal_nan=True):
                        raise ConversionError(f'変換した値が元と違う: {target_path}（{rows.start}〜{rows.stop} 行）')
    return


def _buildState(config_dir_path, initial_value):
    session_info = _readSessionInfo(config_dir_path) or {}
    with open(config_dir_path / 'config.yaml', encoding='utf-8') as f:
        buffer_info = yaml.safe_load(f)['framework']['apex']['buffer']
    size, file_capacity = buffer_info['size'], buffer_info['file_capacity']

    session = {}
    for name in checkpoint.SESSION_FILE_NAMES:
        path = config_dir_path / 'session' / f"{name}.csv"
        if path.exists():
            session[name] = pd.read_csv(path)
    num_episodes = len(session['session']) if 'session' in session else 0

    old_buffer_info = session_info.get('buffer', {})
    current_size = old_buffer_info.get('current_size', 0)
    tree_path = config_dir_path / 'buffer' / 'tree.h5'
    if current_size and not tree_path.exists():
        # バッファを写していないコピーなど。モデルと記録だけを変換し，バッファは空から始める
        print(f'  注意: 優先度（{tree_path.name}）がないので，バッファは空にする')
        current_size = 0
    if current_size:
        with h5py.File(tree_path, 'r') as tree_obj:
            tree_array = tree_obj['tree_array'][:]
        priorities = tree_array[(len(tree_array) + 1) // 2 - 1:]
    else:
        priorities = np.zeros(size)

    target_path = config_dir_path / 'model' / 'target_q_net.pth'
    optimizer_path = config_dir_path / 'optimizer' / 'optimizer.pth'
    model = checkpoint.loadTorch(checkpoint.modelPath(config_dir_path))
    state = {
        'episode': num_episodes,
        'update_count': session_info.get('target_network', {}).get('update_count', 0),
        'model': model,
        'target_model': checkpoint.loadTorch(target_path) if target_path.exists() else model,
        'optimizer': checkpoint.loadTorch(optimizer_path) if optimizer_path.exists() else None,
        'buffer': {
            'new_data_count': old_buffer_info.get('new_data_count', 0) if current_size else 0,
            'next_data_id': old_buffer_info.get('next_data_id', 0) if current_size else 0,
            'sampler': stateFromPriorities(size, current_size, priorities, initial_value),
        },
        'session': session,
    }
    return state, current_size, size, file_capacity


def _isSame(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(_isSame(a[key], b[key]) for key in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_isSame(x, y) for x, y in zip(a, b))
    if hasattr(a, 'detach'):
        a, b = a.detach().cpu().numpy(), b.detach().cpu().numpy()
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b, equal_nan=np.issubdtype(a.dtype, np.floating))
    if isinstance(a, pd.DataFrame):
        return a.equals(b)
    return a == b


def _moveOnce(source, target):
    """すでに移してあれば何もしない（途中で止まった後の続き）。"""
    if source.exists() and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)


def _swap(config_dir_path):
    """元のファイルを legacy/ に移し，変換したものを置く。どこで止まっても，もう一度呼べば続きから進む。"""
    work_dir_path = config_dir_path / WORK_DIR_NAME
    legacy_dir_path = config_dir_path / 'legacy'
    for name in ('optimizer', 'model/target_q_net.pth', 'session/session.json'):
        _moveOnce(config_dir_path / name, legacy_dir_path / name)
    if (work_dir_path / 'buffer').exists():
        # 変換済みのバッファをまだ置いていない = buffer/ にあるのは元のもの
        _moveOnce(config_dir_path / 'buffer', legacy_dir_path / 'buffer')
        (work_dir_path / 'buffer').rename(config_dir_path / 'buffer')
    _moveOnce(work_dir_path / 'checkpoint', config_dir_path / 'checkpoint')
    shutil.rmtree(work_dir_path)


def convertConfigDir(config_dir_path, initial_value=500.0):
    status = getStatus(config_dir_path)
    if status == 'interrupted':
        _swap(config_dir_path)
        return
    if status != 'old':
        return
    if (config_dir_path / 'legacy').exists():
        raise ConversionError(f'legacy/ がすでにあるので変換しない: {config_dir_path}')

    work_dir_path = config_dir_path / WORK_DIR_NAME
    if work_dir_path.exists():
        shutil.rmtree(work_dir_path)        # 前の変換が途中で止まったときの作りかけ（元のファイルは入っていない）
    work_dir_path.mkdir()

    state, current_size, size, file_capacity = _buildState(config_dir_path, initial_value)
    _convertBuffer(config_dir_path / 'buffer', work_dir_path / 'buffer', current_size, size, file_capacity)
    checkpoint.saveCheckpoint(work_dir_path, state)
    if not _isSame(state, {key: value for key, value in checkpoint.loadCheckpoint(work_dir_path).items() if key != 'version'}):
        raise ConversionError(f'保存した状態が元と違う: {config_dir_path}')
    (work_dir_path / READY_FILE_NAME).touch()
    _swap(config_dir_path)
    return


def _dirSize(path):
    return sum(file.stat().st_size for file in path.rglob('*') if file.is_file()) if path.exists() else 0


def convertAll(drl_dir_path, dry_run=False, initial_value=500.0):
    """変換した（dry_run なら変換する）ディレクトリの一覧を返す。"""
    labels = {'converted': '変換済み', 'old': '変換する', 'interrupted': '変換の続きから', 'empty': '学習データなし'}
    targets = []
    for path in findConfigDirs(drl_dir_path):
        status = getStatus(path)
        size_text = f'，バッファ {_dirSize(path / "buffer") / 1e9:.2f} GB' if status == 'old' else ''
        print(f'{path.relative_to(drl_dir_path).as_posix()}: {labels[status]}{size_text}', flush=True)
        if status in ('old', 'interrupted'):
            targets.append(path)
    if dry_run or not targets:
        return targets

    # 元のファイルを残すので，変換後のバッファの分だけ空きが要る
    required = sum(_dirSize(path / 'buffer') for path in targets if getStatus(path) == 'old')
    free = shutil.disk_usage(drl_dir_path).free
    if required > free * 0.9:
        raise ConversionError(f'空き容量が足りない（必要 {required / 1e9:.1f} GB，空き {free / 1e9:.1f} GB）')
    for number, path in enumerate(targets, start=1):
        print(f'[{number}/{len(targets)}] {path.relative_to(drl_dir_path).as_posix()} を変換中', flush=True)
        convertConfigDir(path, initial_value)
    print('終わった。元のファイルは各ディレクトリの legacy/ にある')
    return targets


def main(argv=None):
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(prog='python -m objects.controllers.drl.convert', description='以前の形の学習データを変換する')
    parser.add_argument('--backend', choices=BACKENDS, default='vissim')
    parser.add_argument('--root', type=Path, default=ROOT_DIR_PATH, help='data/ のあるディレクトリ（既定: このリポジトリ）')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--initial-value', type=float, default=500.0, help='当時の priority.initial_value')
    args = parser.parse_args(argv)

    from training.runner import runningBackends
    if args.backend in runningBackends(args.root):
        print('学習の実行中は変換できない（uv run python -m training status で確かめる）', file=sys.stderr)
        return 1
    drl_dir_path = dataDirPath(args.root, args.backend) / 'drl'
    try:
        if not convertAll(drl_dir_path, args.dry_run, args.initial_value):
            print(f'変換するものはない: {drl_dir_path}')
    except ConversionError as error:
        print(f'変換できなかった: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
