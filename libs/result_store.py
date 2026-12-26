"""評価指標と計算時間の結果の読み書き（docs/design/results-parquet.md）。

1 回の実行の結果（.../<手法>/config_<N>/）を，次のファイルにまとめる:

    intersections.parquet   交差点ごとの評価指標（intersection 列 + 評価指標）
    roads.parquet           道路ごとの評価指標（intersection, road 列 + 評価指標）
    calc_time.parquet       制御 1 回ごとの計算時間（intersection 列 + time, value）

以前の形（intersection_<i>/performance_metrics.csv，intersection_<i>/road_<r>/performance_metrics.csv，
intersection_<i>/calc_time.csv）も同じ関数で読める。両方あるときは Parquet を使う。

    uv run python -m libs.result_store convert <ディレクトリ>          # 以前の形の CSV から Parquet を作る（CSV は残す）
    uv run python -m libs.result_store clean <ディレクトリ>            # Parquet と値が同じことを確かめて，CSV を消す
    uv run python -m libs.result_store export <ディレクトリ> <出力先>   # 以前の形の CSV に書き出す（Excel などで見るとき）

<ディレクトリ> の下にある config_<N> をすべて扱う。convert と clean は --dry-run で，何も変えずに予定だけを表示する。
すでにある Parquet は作り直さない（CSV より新しい実行の結果かもしれないため）。シミュレーションの実行中には使わない。
"""
import argparse
import io
import json
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

INTERSECTIONS = 'intersections'
ROADS = 'roads'
CALC_TIME = 'calc_time'
KEY_COLUMNS = {INTERSECTIONS: ['intersection'], ROADS: ['intersection', 'road'], CALC_TIME: ['intersection']}
CSV_PATTERNS = {
    INTERSECTIONS: re.compile(r'intersection_(\d+)/performance_metrics\.csv'),
    ROADS: re.compile(r'intersection_(\d+)/road_(\d+)/performance_metrics\.csv'),
    CALC_TIME: re.compile(r'intersection_(\d+)/calc_time\.csv'),
}
CSV_GLOBS = {
    INTERSECTIONS: 'intersection_*/performance_metrics.csv',
    ROADS: 'intersection_*/road_*/performance_metrics.csv',
    CALC_TIME: 'intersection_*/calc_time.csv',
}
CSV_NAMES = {
    INTERSECTIONS: 'intersection_{}/performance_metrics.csv',
    ROADS: 'intersection_{}/road_{}/performance_metrics.csv',
    CALC_TIME: 'intersection_{}/calc_time.csv',
}
FLOAT_FORMAT = '%.2f'
METADATA_KEY = b'result_store'
CONFIG_PATTERN = re.compile(r'config_\d+')


def _parquetPath(config_dir, kind: str) -> Path:
    return Path(config_dir) / f'{kind}.parquet'


def _roundLikeCsv(df: pd.DataFrame) -> pd.DataFrame:
    """小数 2 桁の CSV に書いて読み直した値にする（np.round は '%.2f' と違う値になることがある）。"""
    return pd.read_csv(io.StringIO(df.to_csv(index=False, float_format=FLOAT_FORMAT)))


def writeTable(config_dir, kind: str, frames: dict) -> None:
    """{キー: DataFrame} を 1 つの Parquet に，値を変えずに書く。キーは (交差点,) または (交差点, 道路)。

    交差点・道路で列の組が違うと，縦に積んだときに欠損の列ができる。読むときに元に戻せるように，
    キーごとの行数・列名・型をメタデータに残す。
    """
    schemas, parts, blocks = [], [], []
    for key in sorted(frames):
        df = frames[key].reset_index(drop=True)
        schema = [[column, str(dtype)] for column, dtype in df.dtypes.items()]
        if schema not in schemas:
            schemas.append(schema)
        parts.append({'key': list(key), 'rows': len(df), 'schema': schemas.index(schema)})
        keys = pd.DataFrame(dict(zip(KEY_COLUMNS[kind], key)), index=df.index)
        blocks.append(pd.concat([keys, df], axis=1))
    table = pa.Table.from_pandas(pd.concat(blocks, ignore_index=True), preserve_index=False)
    metadata = {**(table.schema.metadata or {}), METADATA_KEY: json.dumps({'schemas': schemas, 'parts': parts}).encode()}

    # 書きかけのファイルを残さないように，一時ファイルに書いてから置き換える
    path = _parquetPath(config_dir, kind)
    temporary_path = path.with_name(f'{path.name}.tmp{os.getpid()}')
    try:
        pq.write_table(table.replace_schema_metadata(metadata), temporary_path, compression='zstd')
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _readMetadata(path: Path) -> dict:
    return json.loads(pq.read_schema(path).metadata[METADATA_KEY])


def _readParquet(path: Path, intersections) -> dict:
    table = pq.read_table(path)
    metadata = json.loads(table.schema.metadata[METADATA_KEY])
    df = table.to_pandas()
    frames, start = {}, 0
    for part in metadata['parts']:
        stop = start + part['rows']
        if intersections is None or part['key'][0] in intersections:
            schema = dict(metadata['schemas'][part['schema']])
            frames[tuple(part['key'])] = df.iloc[start:stop][list(schema)].reset_index(drop=True).astype(schema)
        start = stop
    return frames


def csvPaths(config_dir, kind: str) -> dict:
    """以前の形の CSV を {キー: パス} で，キーの番号順に返す。"""
    config_dir = Path(config_dir)
    paths = {}
    for path in config_dir.glob(CSV_GLOBS[kind]):
        match = CSV_PATTERNS[kind].fullmatch(path.relative_to(config_dir).as_posix())
        if match:
            paths[tuple(int(number) for number in match.groups())] = path
    return dict(sorted(paths.items()))


def readTable(config_dir, kind: str, intersections=None) -> dict:
    """{キー: DataFrame}。Parquet があればそれを，なければ CSV を読む。どちらもなければ空。"""
    path = _parquetPath(config_dir, kind)
    if path.exists():
        return _readParquet(path, intersections)
    return {
        key: pd.read_csv(csv_path) for key, csv_path in csvPaths(config_dir, kind).items()
        if intersections is None or key[0] in intersections
    }


def writeRun(config_dir, intersections: dict, roads: dict = None, calc_times: dict = None) -> None:
    """1 回の実行の結果を書く。小数は 2 桁に丸める。

    intersections: {交差点: DataFrame}，roads: {交差点: {道路: DataFrame}}，calc_times: {交差点: DataFrame}
    渡さなかったもの（空のもの）のファイルは作らない。
    """
    tables = {
        INTERSECTIONS: {(i,): df for i, df in intersections.items()},
        ROADS: {(i, r): df for i, road_frames in (roads or {}).items() for r, df in road_frames.items()},
        CALC_TIME: {(i,): df for i, df in (calc_times or {}).items()},
    }
    for kind, frames in tables.items():
        frames = {key: df for key, df in frames.items() if len(df.columns)}   # 評価指標を 1 つも保存しない設定では列がない
        if frames:
            writeTable(config_dir, kind, {key: _roundLikeCsv(df) for key, df in frames.items()})


def readIntersections(config_dir, intersections=None) -> dict:
    """{交差点: 評価指標}。intersections で読む交差点を絞れる。"""
    return {key[0]: df for key, df in readTable(config_dir, INTERSECTIONS, intersections).items()}


def readRoads(config_dir, intersections=None) -> dict:
    """{交差点: {道路: 評価指標}}。"""
    roads = {}
    for (intersection, road), df in readTable(config_dir, ROADS, intersections).items():
        roads.setdefault(intersection, {})[road] = df
    return roads


def readCalcTimes(config_dir, intersections=None) -> dict:
    """{交差点: 計算時間（time, value）}。記録のない手法では空。"""
    return {key[0]: df for key, df in readTable(config_dir, CALC_TIME, intersections).items()}


def listIntersections(config_dir) -> list:
    """結果のある交差点の番号。"""
    path = _parquetPath(config_dir, INTERSECTIONS)
    if path.exists():
        return [part['key'][0] for part in _readMetadata(path)['parts']]
    return [key[0] for key in csvPaths(config_dir, INTERSECTIONS)]


def csvFrames(config_dir) -> dict:
    """1 回分の結果を {以前の形での CSV の相対パス: DataFrame} で返す（書き出しと，結果どうしの比較に使う）。"""
    return {
        CSV_NAMES[kind].format(*key): df
        for kind in KEY_COLUMNS for key, df in readTable(config_dir, kind).items()
    }


def exportCsv(config_dir, output_dir) -> None:
    """1 回分の結果を，以前の形の CSV で output_dir に書き出す。"""
    for name, df in csvFrames(config_dir).items():
        path = Path(output_dir) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)


# --- 変換・削除・書き出しのコマンド ---

def findRuns(root) -> list:
    """root の下の，結果のある config_<N> のディレクトリ（root 自身も含む）。"""
    runs = []
    for directory, names, files in os.walk(root):
        if not CONFIG_PATTERN.fullmatch(Path(directory).name):
            continue
        if any(name.startswith('intersection_') for name in names) or f'{INTERSECTIONS}.parquet' in files:
            runs.append(Path(directory))
        names.clear()   # 結果の中までは探さない
    return sorted(runs)


def _isSame(left: dict, right: dict) -> bool:
    return left.keys() == right.keys() and all(
        list(left[key].columns) == list(right[key].columns) and left[key].equals(right[key]) for key in left
    )


def convertRun(config_dir: Path, dry_run: bool = False) -> tuple:
    """CSV から Parquet を作り，読み直して CSV と同じことを確かめる。(扱った CSV の数, 問題) を返す。"""
    count, problems = 0, []
    for kind in KEY_COLUMNS:
        paths = csvPaths(config_dir, kind)
        if not paths or _parquetPath(config_dir, kind).exists():
            continue
        try:
            frames = {key: pd.read_csv(path) for key, path in paths.items()}
            if not dry_run:
                writeTable(config_dir, kind, frames)
                if not _isSame(_readParquet(_parquetPath(config_dir, kind), None), frames):
                    _parquetPath(config_dir, kind).unlink()
                    raise ValueError('書いた Parquet の値が CSV と違う')
            count += len(paths)
        except Exception as error:   # 1 回分の問題で全体を止めず，最後にまとめて知らせる
            problems.append(f'{config_dir} の {kind}: {error}')
    return count, problems


def cleanRun(config_dir: Path, dry_run: bool = False) -> tuple:
    """すべての CSV が Parquet と同じときだけ，その実行の CSV を消す。(消した CSV の数, 問題) を返す。"""
    targets, problems = [], []
    for kind in KEY_COLUMNS:
        paths = csvPaths(config_dir, kind)
        if not paths:
            continue
        try:
            if not _parquetPath(config_dir, kind).exists():
                raise ValueError('Parquet がない')
            if not _isSame(_readParquet(_parquetPath(config_dir, kind), None), {key: pd.read_csv(path) for key, path in paths.items()}):
                raise ValueError('Parquet と CSV の値か，交差点・道路の組が違う')
            targets += paths.values()
        except Exception as error:
            problems.append(f'{config_dir} の {kind}: {error}')
    if problems:
        return 0, problems
    if not dry_run:
        for path in targets:
            path.unlink()
        for directory in sorted({p for path in targets for p in (path.parent, path.parent.parent)} - {config_dir}, reverse=True):
            if directory != config_dir and config_dir in directory.parents and not any(directory.iterdir()):
                directory.rmdir()
    return len(targets), []


def _exportRun(config_dir: Path, root: Path, output_dir: Path) -> tuple:
    target_dir = output_dir / config_dir.relative_to(root)
    exportCsv(config_dir, target_dir)
    for source_dir in (config_dir, config_dir.parent.parent):   # 手法の設定と，シミュレーターの設定
        source = source_dir / 'config.yaml'
        if source.exists() and source_dir.is_relative_to(root):
            shutil.copy2(source, output_dir / source.relative_to(root))
    return len(csvFrames(config_dir)), []


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest='command', required=True)
    for name in ('convert', 'clean', 'export'):
        subparser = subparsers.add_parser(name)
        subparser.add_argument('root', type=Path)
        if name == 'export':
            subparser.add_argument('output', type=Path)
        else:
            subparser.add_argument('--dry-run', action='store_true', help='何も変えずに，対象の数と問題だけを表示する')
        subparser.add_argument('--jobs', type=int, default=4, help='並列に処理するプロセス数')
    args = parser.parse_args(argv)
    if not args.root.is_dir():
        parser.error(f'ディレクトリがありません: {args.root}')

    runs = findRuns(args.root)
    if args.command == 'export':
        work = partial(_exportRun, root=args.root, output_dir=args.output)
    else:
        work = partial({'convert': convertRun, 'clean': cleanRun}[args.command], dry_run=args.dry_run)
    if args.jobs > 1 and len(runs) > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            results = list(executor.map(work, runs, chunksize=4))
    else:
        results = [work(run) for run in runs]

    problems = [problem for _, run_problems in results for problem in run_problems]
    for problem in problems:
        print(f'NG  {problem}')
    done = {'convert': '変換した', 'clean': '消した', 'export': '書き出した'}[args.command]
    if getattr(args, 'dry_run', False):
        done = {'convert': '変換する', 'clean': '消す'}[args.command]
    print(f'{len(runs)} 回分の結果: {done} CSV {sum(count for count, _ in results)} 個，問題 {len(problems)} 件')
    return 1 if problems else 0


if __name__ == '__main__':
    raise SystemExit(main())
