"""DRL の学習の状態の保存と読み込み（docs/design/learning-data-storage.md）。

- checkpoint/latest.pth: 再開に使うものを 1 つにまとめたもの。これが正で，ほかのファイルはここから作り直せる
- model/q_net.pth: 最新のモデル（test 用），model/history/ep<番号>.pth: 途中のモデル
- session/*.csv: 学習の記録
"""
import io
import os
import time

import numpy as np
import pandas as pd
import torch

CHECKPOINT_VERSION = 1
SESSION_FILE_NAMES = ('session', 'active_phases', 'epsilon_record')
CONVERT_COMMAND = 'uv run python -m objects.controllers.drl.convert'


def checkpointPath(config_dir_path):
    return config_dir_path / 'checkpoint' / 'latest.pth'


def modelPath(config_dir_path):
    return config_dir_path / 'model' / 'q_net.pth'


def historyPath(config_dir_path, episode):
    return config_dir_path / 'model' / 'history' / f"ep{episode:04d}.pth"


def replaceFile(path, write):
    """write(ファイル) で一時ファイルに書いてから置き換える。途中で落ちても，前のファイルが残る。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + '.tmp')
    with open(tmp_path, 'wb') as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(5):
        try:
            os.replace(tmp_path, path)
            return
        except PermissionError:
            # Windows では，ほかのプロセスが読んでいる間は置き換えられない
            if attempt == 4:
                raise
            time.sleep(0.2 * (attempt + 1))


def saveTorch(value, path):
    replaceFile(path, lambda f: torch.save(value, f))


def loadTorch(path, device='cpu'):
    return torch.load(path, map_location=device, weights_only=True)


def _toTensors(value):
    if isinstance(value, dict):
        return {key: _toTensors(item) for key, item in value.items()}
    return torch.from_numpy(value) if isinstance(value, np.ndarray) else value


def _toArrays(value):
    if isinstance(value, dict):
        return {key: _toArrays(item) for key, item in value.items()}
    return value.cpu().numpy() if isinstance(value, torch.Tensor) else value


def _toCsvText(df):
    return df.to_csv(index=False, lineterminator='\n')


def saveCheckpoint(config_dir_path, state):
    """state: episode, update_count, model, target_model, optimizer, buffer（ApexBuffer.getState），session（{名前: DataFrame}）"""
    saveTorch({
        **state,
        'version': CHECKPOINT_VERSION,
        'buffer': _toTensors(state['buffer']),
        'session': {name: _toCsvText(df) for name, df in state['session'].items() if df is not None},
    }, checkpointPath(config_dir_path))


def loadCheckpoint(config_dir_path, device='cpu'):
    """保存した状態を返す。まだなければ None。以前の形の学習データだけがあればエラーにする。"""
    path = checkpointPath(config_dir_path)
    if not path.exists():
        if modelPath(config_dir_path).exists() or (config_dir_path / 'session' / 'session.json').exists():
            raise ValueError(f"以前の形の学習データです: {config_dir_path}。`{CONVERT_COMMAND}` で変換してください（config/training/README.md）")
        return None
    state = loadTorch(path, device)
    if state['version'] != CHECKPOINT_VERSION:
        raise ValueError(f"Not supported checkpoint version: {state['version']} ({path})")
    state['buffer'] = _toArrays(state['buffer'])
    state['session'] = {name: pd.read_csv(io.StringIO(text)) for name, text in state['session'].items()}
    return state


def writeDerivedFiles(config_dir_path, state):
    """最新のモデルと記録の CSV を state から書く。"""
    saveTorch(state['model'], modelPath(config_dir_path))
    for name, df in state['session'].items():
        if df is not None:
            text = _toCsvText(df)
            replaceFile(config_dir_path / 'session' / f"{name}.csv", lambda f: f.write(text.encode('utf-8')))


def restoreDerivedFiles(config_dir_path, state):
    """保存の途中で落ちていたら（記録の行数が違う・ファイルがない），CSV とモデルを作り直す。"""
    session_path = config_dir_path / 'session' / 'session.csv'
    if modelPath(config_dir_path).exists() and session_path.exists():
        if len(pd.read_csv(session_path)) == state['episode']:
            return False
    writeDerivedFiles(config_dir_path, state)
    return True


def loadTestModel(config_dir_path, test_checkpoint, device='cpu'):
    """test で使うモデルの重み。latest で，まだ学習していなければ None。"""
    if test_checkpoint == 'latest':
        path = modelPath(config_dir_path)
        return loadTorch(path, device) if path.exists() else None
    path = historyPath(config_dir_path, int(test_checkpoint))
    if not path.exists():
        saved = sorted(int(p.stem[2:]) for p in path.parent.glob('ep*.pth'))
        raise ValueError(f"エピソード {test_checkpoint} のモデルがありません: {config_dir_path}（あるもの: {saved or 'なし'}）")
    return loadTorch(path, device)
