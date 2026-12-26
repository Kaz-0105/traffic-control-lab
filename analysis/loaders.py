"""一覧表の行から，結果のファイルを読み込む。

    loadScenarioValues  交差点ごとの要約値（requires: summary）
    loadSeries          時系列などをそのまま縦に積んだもの（requires: time_series / phase_series / road_series / calc_time / session）
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from analysis.metrics import summarizeTimeSeries
from libs.result_store import readCalcTimes, readIntersections, readRoads

SCENARIO_COLUMNS = ['method', 'layout', 'inflow', 'simulator_id', 'config_id', 'intersection']
SESSION_COLUMNS = ['method', 'simulator_id', 'config_id']


def _mapRuns(rows: list, readRun, jobs: int) -> list:
    """同じ実行（path）の行をまとめて readRun(path, 行のリスト) に渡し，結果を行の順に並べて返す。

    1 回の実行の全交差点が 1 つのファイルに入っているので，交差点ごとに読み直さないようにする。
    """
    positions = {}
    for position, row in enumerate(rows):
        positions.setdefault(row['path'], []).append(position)

    def read(item):
        path, indexes = item
        return zip(indexes, readRun(path, [rows[i] for i in indexes]))

    results = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as executor:
        for pairs in executor.map(read, positions.items()):
            for position, result in pairs:
                results[position] = result
    return results


def loadScenarioValues(selected: pd.DataFrame, metric_names: list, params: dict = None, jobs: int = 8) -> pd.DataFrame:
    """選んだ行（交差点ごと）の要約値を，1 行 1 交差点の整然データにして返す。

    Args:
        selected: methods.selectMethods で選んだ行（`method` 列がある）
        metric_names: 指標の名前（analysis.metrics.METRICS のキー）
        params: 指標の計算に使う値（delay_type など）。time_step は行の sim.time_step を使う
        jobs: 結果を並列に読むスレッド数
    """
    params = params or {}

    def summarizeRow(row, df) -> dict:
        row_params = dict(params)
        if 'sim.time_step' in row and pd.notna(row['sim.time_step']):
            row_params.setdefault('time_step', row['sim.time_step'])
        values = summarizeTimeSeries(df, metric_names, row_params)
        return {**{key: row[key] for key in SCENARIO_COLUMNS}, **values}

    def summarizeRun(path, rows) -> list:
        frames = readIntersections(path, {row['intersection'] for row in rows})
        return [summarizeRow(row, frames[row['intersection']]) for row in rows]

    records = _mapRuns([row for _, row in selected.iterrows()], summarizeRun, jobs)

    values = pd.DataFrame(records, columns=SCENARIO_COLUMNS + list(metric_names))
    if 'method' in selected and isinstance(selected['method'].dtype, pd.CategoricalDtype):
        values['method'] = pd.Categorical(values['method'], dtype=selected['method'].dtype)
    return values


def _withMethodOrder(df: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    if 'method' in selected and isinstance(selected['method'].dtype, pd.CategoricalDtype):
        df['method'] = pd.Categorical(df['method'], dtype=selected['method'].dtype)
    return df


def _timeStep(row):
    value = row.get('sim.time_step') if hasattr(row, 'get') else None
    return value if value is not None and pd.notna(value) else None


def _readRun(path, rows: list, requires: str) -> list:
    """1 回の実行の結果から，rows の交差点ごとに DataFrame のリストを返す（requires のデータがなければ空）。"""
    ids = {row['intersection'] for row in rows}
    if requires in ('time_series', 'phase_series'):
        base = readIntersections(path, ids)
        roads = readRoads(path, ids) if requires == 'time_series' else {}
    elif requires == 'road_series':
        roads = readRoads(path, ids)
    elif requires == 'calc_time':
        calc_times = readCalcTimes(path, ids)
    else:
        raise ValueError(f"読み込むデータの種類 '{requires}' には対応していません")

    results = []
    for row in rows:
        i = row['intersection']
        if requires == 'time_series':
            road_frames = [
                df.drop(columns=['time'], errors='ignore').add_suffix(f'_road{road}') for road, df in roads.get(i, {}).items()
            ]
            frames = [pd.concat([base[i], *road_frames], axis=1)]
        elif requires == 'phase_series':
            frames = [base[i][[c for c in base[i].columns if c in ('time', 'phase')]]] if 'phase' in base[i] else []
        elif requires == 'road_series':
            frames = [df.assign(road=road) for road, df in roads.get(i, {}).items()]
        else:
            frames = [calc_times[i].rename(columns={'value': 'calc_time'})] if i in calc_times else []
        results.append([_withScenarioColumns(row, df) for df in frames])
    return results


def _withScenarioColumns(row, df: pd.DataFrame) -> pd.DataFrame:
    keys = {**{key: row[key] for key in SCENARIO_COLUMNS}, 'time_step': _timeStep(row)}
    front = ['road'] if 'road' in df.columns else []
    df = df[front + [c for c in df.columns if c not in front]]
    return pd.concat([pd.DataFrame({k: [v] * len(df) for k, v in keys.items()}), df.reset_index(drop=True)], axis=1)


def _readSession(row, layouts=None, inflows=None) -> list:
    df = pd.read_csv(Path(row['path']) / 'session' / 'session.csv')
    if 'turn_ratio' in df.columns:
        # 右左折率のある記録は，結果と同じく layout を「<レイアウト>/<右左折率>」にする
        has_turn_ratio = df['turn_ratio'].notna()
        df['layout'] = df['layout'].astype(str).where(~has_turn_ratio, df['layout'].astype(str) + '/' + df['turn_ratio'].astype(str))
    if layouts is not None:
        df = df[df['layout'].isin(layouts)]
    if inflows is not None:
        df = df[df['inflow'].isin(inflows)]
    keys = pd.DataFrame({key: [row[key]] * len(df) for key in SESSION_COLUMNS})
    return [pd.concat([keys, df.reset_index(drop=True)], axis=1)]


def loadSeries(selected: pd.DataFrame, requires: str, layouts: list = None, inflows: list = None,
               jobs: int = 8) -> pd.DataFrame:
    """選んだ行のファイルを読み，縦に積んで返す。

    requires:
        time_series   交差点ごとの時系列（道路ごとの結果があれば <列>_road<番号> の列を足す）
        phase_series  交差点ごとの時系列の time と phase だけ（phase のない結果は飛ばす）
        road_series   道路ごとの時系列（road 列を足す）
        calc_time     制御 1 回ごとの計算時間（value 列を calc_time にする。記録がなければ飛ばす）
        session       drl/simulator_*/config_*/session/session.csv（学習の記録。layouts・inflows で絞る）

    交差点の結果には SCENARIO_COLUMNS と time_step（sim.time_step）を，学習記録には SESSION_COLUMNS を前に付ける。
    """
    rows = [row for _, row in selected.iterrows()]
    if requires == 'session':
        def readRun(path, rows):
            return [_readSession(row, layouts, inflows) for row in rows]
        key_columns = SESSION_COLUMNS
    else:
        def readRun(path, rows):
            return _readRun(path, rows, requires)
        key_columns = SCENARIO_COLUMNS + ['time_step']

    frames = [df for result in _mapRuns(rows, readRun, jobs) for df in result]
    frames = [df for df in frames if not df.empty]
    if not frames:
        return pd.DataFrame(columns=key_columns)
    return _withMethodOrder(pd.concat(frames, ignore_index=True), selected)


def findLayoutDir(layout: str, layout_root: Path = None) -> Path:
    """layout/<グループ>/<layout>/ を名前で探す（layout が「<レイアウト>/<右左折率>」なら / の前。legacy/ は探さない）。"""
    from analysis import ROOT_DIR
    layout_root = Path(layout_root or ROOT_DIR / 'layout')
    name = layout.split('/')[0]
    found = [p for p in layout_root.glob(f"*/{name}") if p.is_dir() and p.parent.name != 'legacy']
    if not found:
        raise FileNotFoundError(f"レイアウト '{layout}' が {layout_root} にありません")
    return found[0]


def readIntersectionNames(layout: str, layout_root: Path = None) -> dict:
    """{交差点番号: 名前}（layout/<グループ>/<layout>/intersections.csv の name）。"""
    intersections = pd.read_csv(findLayoutDir(layout, layout_root) / 'intersections.csv', encoding='utf-8-sig')
    return dict(zip(intersections['id'].astype(int), intersections['name'].astype(str)))
