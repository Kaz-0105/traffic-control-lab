"""需要のパターン（流入量・右左折率）を読み，道路・交差点ごとの値に展開して検査する。

パターンはレイアウトの `demand/<種類>/<ID>.yaml` に 1 ファイル 1 つずつ置く。ファイル名が ID で，
`config.yaml` の `experiment.inflow` / `experiment.turn_ratio` に書く。書き方は layout/README.md。

    # demand/inflows/<ID>.yaml
    description: <説明>
    default: <台/時>               # roads に書かない流入道路の値（省略可）
    roads: {<道路の番号>: <台/時>}   # 省略可

    # demand/turn_ratios/<ID>.yaml
    description: <説明>
    default: <テンプレート ID>                                       # 省略可
    intersections: {<交差点の番号>: <テンプレート ID>}                # 省略可
    roads: {<交差点の番号>: {<流入道路の順番>: <テンプレート ID>}}     # 省略可

値は細かく書いたものが優先される（roads > intersections > default）。
テンプレート ID は config/meta/turn_ratio/turn_ratio_<道路数>.csv の id。
"""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import yaml

DEMAND_DIR_NAME = 'demand'
INFLOWS = 'inflows'
TURN_RATIOS = 'turn_ratios'
KINDS = (INFLOWS, TURN_RATIOS)

INFLOW_KEYS = {'description', 'default', 'roads'}
TURN_RATIO_KEYS = {'description', 'default', 'intersections', 'roads'}


class DemandPatternError(ValueError):
    """パターンが見つからない，または中身が正しくない。"""


# ---------------------------------------------------------------- レイアウトの形

@dataclass
class LayoutTopology:
    """パターンの検査に使う，レイアウトの形。"""
    entry_road_ids: list[int]                     # 流入道路（main のリンクに Vissim の流入がある道路）
    input_road_orders: dict[int, list[int]]       # 交差点の番号 -> 流入道路の順番
    road_connections: list[tuple[int, int]]       # (交差点の流出道路, 次の交差点の流入道路)。1 本の形なら同じ番号

    @property
    def connected(self) -> bool:
        """交差点どうしが道路でつながっているか。"""
        return len(self.road_connections) > 0


def layoutTopology(road_link_tags: pd.DataFrame, intersection_road_tags: pd.DataFrame, inpx: dict) -> LayoutTopology:
    """レイアウトの CSV と .inpx（readInpx の結果）から，流入道路と道路のつながりを求める。

    つながりの決め方は NetworkBuilder._connectLinks と同じ（流出道路のリンクから出るコネクターが，
    流入道路のリンクに入る）。交差点の間の道路が 1 本の形なら，流入と流出の両方に登録された道路がつながりになる。
    """
    road_of_link = {int(row.link_id): int(row.road_id) for row in road_link_tags.itertuples()}
    main_link_road = {
        int(row.link_id): int(row.road_id) for row in road_link_tags.itertuples() if row.type == 'main'
    }
    input_tags = intersection_road_tags[intersection_road_tags['type'] == 'input']
    output_road_ids = set(intersection_road_tags.loc[intersection_road_tags['type'] == 'output', 'road_id'].astype(int))
    input_road_ids = set(input_tags['road_id'].astype(int))

    entry_road_ids = []
    for vehicle_input in inpx['vehicle_inputs']:
        link_no = int(vehicle_input['link'])
        if link_no not in main_link_road:
            raise DemandPatternError(
                f"Vissim の流入 {vehicle_input['no']} があるリンク {link_no} は，どの道路の main のリンクでもありません"
            )
        entry_road_ids.append(main_link_road[link_no])

    input_road_orders = {}
    for row in input_tags.itertuples():
        input_road_orders.setdefault(int(row.intersection_id), []).append(int(row.order_id))

    single_road_ids = output_road_ids & input_road_ids
    road_connections = {(road_id, road_id) for road_id in single_road_ids}
    for link in inpx['links']:
        if link.get('from_link') is None:
            continue
        from_road = road_of_link.get(link['from_link'])
        to_road = road_of_link.get(link['to_link'])
        # 1 本の形の道路から出るコネクターは，交差点の中か右左折の分岐なので，道路どうしのつながりではない
        if from_road in output_road_ids - single_road_ids and to_road in input_road_ids - single_road_ids:
            road_connections.add((from_road, to_road))

    return LayoutTopology(
        entry_road_ids=sorted(set(entry_road_ids)),
        input_road_orders={i: sorted(orders) for i, orders in sorted(input_road_orders.items())},
        road_connections=sorted(road_connections),
    )


def readLayoutTopology(layout_dir_path: Path) -> LayoutTopology:
    """レイアウトのディレクトリ（CSV と vissim/network.inpx）から LayoutTopology を作る。"""
    # SUMO の変換にも使う .inpx の読み込み（xml だけで読む。SUMO は要らない）
    from objects.simulator.backends.sumo.inpx_topology import readInpx
    from libs.layout import getVissimFilePathMap

    layout_dir_path = Path(layout_dir_path)
    return layoutTopology(
        pd.read_csv(layout_dir_path / 'road_link_tags.csv', index_col=False),
        pd.read_csv(layout_dir_path / 'intersection_road_tags.csv', index_col=False),
        readInpx(getVissimFilePathMap(layout_dir_path)['inpx']),
    )


def loadTemplateIds(root_dir_path: Path) -> dict[int, set[int]]:
    """交差点の道路数 -> 使える右左折率テンプレート ID（config/meta/turn_ratio/turn_ratio_<道路数>.csv）。"""
    template_ids = {}
    for path in (Path(root_dir_path) / 'config' / 'meta' / 'turn_ratio').glob('turn_ratio_*.csv'):
        match = re.fullmatch(r'turn_ratio_(\d+)\.csv', path.name)
        if match:
            template_ids[int(match[1])] = set(pd.read_csv(path, index_col=False, encoding='utf-8-sig')['id'].astype(int))
    return template_ids


# ---------------------------------------------------------------- ファイル

def patternDirPath(layout_dir_path: Path, kind: str) -> Path:
    if kind not in KINDS:
        raise ValueError(f"Unknown demand kind: {kind} (one of {', '.join(KINDS)})")
    return Path(layout_dir_path) / DEMAND_DIR_NAME / kind


def listPatternIds(layout_dir_path: Path, kind: str) -> list[str]:
    """レイアウトにあるパターンの ID（ファイル名）を名前の順に。"""
    dir_path = patternDirPath(layout_dir_path, kind)
    return sorted(path.stem for path in dir_path.glob('*.yaml'))


def onlyPatternId(layout_dir_path: Path, kind: str) -> str:
    """レイアウトにパターンが 1 つしかないときの ID（2 つ以上あれば，どれを使うか決められないのでエラー）。"""
    pattern_ids = listPatternIds(layout_dir_path, kind)
    if len(pattern_ids) != 1:
        raise DemandPatternError(
            f"{kind} のパターンが 1 つではないので，どれを使うか指定してください: {', '.join(pattern_ids) or '(なし)'}"
        )
    return pattern_ids[0]


def loadPattern(layout_dir_path: Path, kind: str, pattern_id: str) -> dict:
    """パターンの YAML をそのまま dict で返す（展開・検査はしない）。"""
    path = patternDirPath(layout_dir_path, kind) / f'{pattern_id}.yaml'
    if not path.exists():
        available = ', '.join(listPatternIds(layout_dir_path, kind)) or '(なし)'
        raise DemandPatternError(
            f"{kind} のパターン {pattern_id} がありません: {path}\n使えるパターン: {available}"
        )
    with open(path, encoding='utf-8') as f:
        pattern = yaml.safe_load(f)
    if not isinstance(pattern, dict):
        raise DemandPatternError(f"パターンが YAML の対応表になっていません: {path}")
    return pattern


# ---------------------------------------------------------------- 共通の検査

def _isNonNegativeNumber(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0


def _isId(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _checkCommon(pattern, allowed_keys) -> list[str]:
    if not isinstance(pattern, dict):
        return ['パターンが対応表（key: value）になっていません']
    errors = []
    unknown = sorted(str(key) for key in set(pattern) - allowed_keys)
    if unknown:
        errors.append(f"知らないキーがあります: {', '.join(unknown)}（使えるのは {', '.join(sorted(allowed_keys))}）")
    description = pattern.get('description')
    if not isinstance(description, str) or description.strip() == '':
        errors.append('description（パターンの説明）を書いてください')
    return errors


def _mapping(pattern, key) -> dict:
    value = pattern.get(key)
    return value if isinstance(value, dict) else {}


def _joinIds(ids) -> str:
    return ', '.join(str(i) for i in sorted(ids))


# ---------------------------------------------------------------- 流入量

def checkInflows(pattern: dict, entry_road_ids: Iterable[int]) -> list[str]:
    """流入量のパターンの間違い（なければ空のリスト）。entry_road_ids は Vissim の流入がある道路。"""
    errors = _checkCommon(pattern, INFLOW_KEYS)
    if not isinstance(pattern, dict):
        return errors
    entry_road_ids = set(entry_road_ids)

    if 'default' in pattern and not _isNonNegativeNumber(pattern['default']):
        errors.append(f"default は 0 以上の数（台/時）にしてください: {pattern['default']!r}")
    if 'roads' in pattern and not isinstance(pattern['roads'], dict):
        errors.append('roads は {道路の番号: 台/時} の対応表にしてください')

    roads = _mapping(pattern, 'roads')
    not_entry = [road_id for road_id in roads if road_id not in entry_road_ids]
    if not_entry:
        errors.append(f"流入道路でない道路が roads にあります: {_joinIds(map(str, not_entry))}（流入道路: {_joinIds(entry_road_ids)}）")
    for road_id, volume in roads.items():
        if not _isNonNegativeNumber(volume):
            errors.append(f"道路 {road_id} の流入量は 0 以上の数にしてください: {volume!r}")

    if 'default' not in pattern:
        missing = entry_road_ids - set(roads)
        if missing:
            errors.append(f"流入量のない流入道路があります: {_joinIds(missing)}（default を書くか roads に足してください）")
    return errors


def expandInflows(pattern: dict, entry_road_ids: Iterable[int]) -> dict[int, float]:
    """道路の番号 -> 流入量 [台/時]（流入道路すべて）。"""
    entry_road_ids = sorted(entry_road_ids)
    errors = checkInflows(pattern, entry_road_ids)
    if errors:
        raise DemandPatternError('\n'.join(errors))
    roads = _mapping(pattern, 'roads')
    return {road_id: roads.get(road_id, pattern.get('default')) for road_id in entry_road_ids}


# ---------------------------------------------------------------- 右左折率

def checkTurnRatios(pattern: dict, input_road_orders: dict[int, Iterable[int]],
                    template_ids: dict[int, Iterable[int]]) -> list[str]:
    """右左折率のパターンの間違い（なければ空のリスト）。

    input_road_orders: 交差点の番号 -> 流入道路の順番（intersection_road_tags.csv の order_id）
    template_ids: 交差点の道路数 -> 使えるテンプレート ID
    """
    errors = _checkCommon(pattern, TURN_RATIO_KEYS)
    if not isinstance(pattern, dict):
        return errors
    input_road_orders = {i: set(orders) for i, orders in input_road_orders.items()}

    for key in ('intersections', 'roads'):
        if key in pattern and not isinstance(pattern[key], dict):
            errors.append(f'{key} は対応表にしてください')
    intersections = _mapping(pattern, 'intersections')
    roads = _mapping(pattern, 'roads')

    unknown_intersections = [i for i in set(intersections) | set(roads) if i not in input_road_orders]
    if unknown_intersections:
        errors.append(f"ない交差点があります: {_joinIds(map(str, unknown_intersections))}（交差点: {_joinIds(input_road_orders)}）")
    for intersection_id, orders in roads.items():
        if intersection_id not in input_road_orders:
            continue
        if not isinstance(orders, dict):
            errors.append(f'roads の交差点 {intersection_id} は {{流入道路の順番: テンプレート ID}} にしてください')
            continue
        unknown_orders = [order for order in orders if order not in input_road_orders[intersection_id]]
        if unknown_orders:
            errors.append(f"交差点 {intersection_id} にない流入道路の順番があります: {_joinIds(map(str, unknown_orders))}")

    for intersection_id, orders in sorted(input_road_orders.items()):
        num_roads = len(orders)
        usable = set(template_ids.get(num_roads, ()))
        for order in sorted(orders):
            template_id = _turnRatioTemplateId(pattern, intersection_id, order)
            if template_id is None:
                errors.append(f"交差点 {intersection_id} の流入道路 {order} にテンプレートがありません（default を書くか intersections / roads に足してください）")
            elif not _isId(template_id) or template_id not in usable:
                errors.append(
                    f"交差点 {intersection_id} の流入道路 {order}: テンプレート {template_id!r} は "
                    f"turn_ratio_{num_roads}.csv にありません（使えるのは {_joinIds(usable)}）"
                )
    return errors


def _turnRatioTemplateId(pattern, intersection_id, order):
    roads = _mapping(pattern, 'roads')
    orders = roads.get(intersection_id)
    if isinstance(orders, dict) and order in orders:
        return orders[order]
    intersections = _mapping(pattern, 'intersections')
    if intersection_id in intersections:
        return intersections[intersection_id]
    return pattern.get('default')


def expandTurnRatios(pattern: dict, input_road_orders: dict[int, Iterable[int]],
                     template_ids: dict[int, Iterable[int]]) -> dict[tuple[int, int], int]:
    """(交差点の番号, 流入道路の順番) -> テンプレート ID（全交差点のすべての流入道路）。"""
    errors = checkTurnRatios(pattern, input_road_orders, template_ids)
    if errors:
        raise DemandPatternError('\n'.join(errors))
    return {
        (intersection_id, order): _turnRatioTemplateId(pattern, intersection_id, order)
        for intersection_id, orders in sorted(input_road_orders.items())
        for order in sorted(orders)
    }


# ---------------------------------------------------------------- レイアウトとパターンの ID から展開する

def resolveDemand(layout_dir_path: Path, root_dir_path: Path, inflow_id: str, turn_ratio_id: str):
    """(道路の番号 -> 流入量 [台/時], (交差点の番号, 流入道路の順番) -> テンプレート ID)。

    config.yaml の experiment.inflow / experiment.turn_ratio から，NetworkBuilder が使う表を作る。
    """
    for kind, pattern_id in ((INFLOWS, inflow_id), (TURN_RATIOS, turn_ratio_id)):
        if pattern_id is None:
            available = ', '.join(listPatternIds(layout_dir_path, kind)) or '(なし)'
            key = 'inflow' if kind == INFLOWS else 'turn_ratio'
            raise DemandPatternError(f"config.yaml の experiment.{key} を書いてください。使えるパターン: {available}")

    topology = readLayoutTopology(layout_dir_path)
    inflow_volumes = expandInflows(loadPattern(layout_dir_path, INFLOWS, inflow_id), topology.entry_road_ids)
    turn_ratio_templates = expandTurnRatios(
        loadPattern(layout_dir_path, TURN_RATIOS, turn_ratio_id), topology.input_road_orders, loadTemplateIds(root_dir_path),
    )
    return inflow_volumes, turn_ratio_templates


# ---------------------------------------------------------------- CLI（list / show / check）
#
#   uv run python -m libs.demand list [--layout <名前>]     パターンの一覧と要約
#   uv run python -m libs.demand show <レイアウト> <ID>      1 つのパターンを道路・交差点ごとの値に展開する
#   uv run python -m libs.demand check [<レイアウト>]        すべてのパターンを検査する
#
# 需要を探す・作るスキル（.claude/skills/demand/）が使う。

ROOT_DIR_PATH = Path(__file__).resolve().parents[1]
KIND_LABELS = {INFLOWS: '流入量（inflows）', TURN_RATIOS: '右左折率（turn_ratios）'}


def listLayoutDirPaths(layout_root_dir_path: Path) -> list[Path]:
    """layout/ の下のレイアウト（legacy/ を除く）を，置き場所の順に。"""
    from libs.layout import LAYOUT_MARKER_FILE_NAME, LEGACY_DIR_NAME

    layout_root_dir_path = Path(layout_root_dir_path)
    return sorted(
        path.parent for path in layout_root_dir_path.rglob(LAYOUT_MARKER_FILE_NAME)
        if LEGACY_DIR_NAME not in path.relative_to(layout_root_dir_path).parts
    )


def loadTemplateRatios(root_dir_path: Path) -> dict[int, dict[int, str]]:
    """交差点の道路数 -> テンプレート ID -> 比（例: '1:3:1'。4 道路なら 左折:直進:右折）。"""
    ratios = {}
    for path in (Path(root_dir_path) / 'config' / 'meta' / 'turn_ratio').glob('turn_ratio_*.csv'):
        match = re.fullmatch(r'turn_ratio_(\d+)\.csv', path.name)
        if not match:
            continue
        table = pd.read_csv(path, index_col=False, encoding='utf-8-sig')
        columns = [column for column in table.columns if re.fullmatch(r'ratio\d+', column)]
        ratios[int(match[1])] = {
            int(row['id']): ':'.join(_formatNumber(row[column]) for column in columns) for _, row in table.iterrows()
        }
    return ratios


def _formatNumber(value) -> str:
    value = float(value)
    return str(int(value)) if value.is_integer() else f'{value:g}'


def _inputRoadPositions(layout_dir_path: Path) -> dict[int, tuple[int, int]]:
    """流入道路の番号 -> (交差点の番号, 流入道路の順番)。"""
    tags = pd.read_csv(Path(layout_dir_path) / 'intersection_road_tags.csv', index_col=False, encoding='utf-8-sig')
    tags = tags[tags['type'] == 'input']
    return {int(row.road_id): (int(row.intersection_id), int(row.order_id)) for row in tags.itertuples()}


def _expand(layout_dir_path, kind, pattern, topology, template_ids):
    if kind == INFLOWS:
        return expandInflows(pattern, topology.entry_road_ids)
    return expandTurnRatios(pattern, topology.input_road_orders, template_ids)


def summarizePattern(kind: str, values: dict, template_ratios: dict, input_road_orders: dict) -> str:
    """展開した値の要約（流入量は最小〜最大と平均，右左折率は使っているテンプレートと数）。"""
    if kind == INFLOWS:
        volumes = list(values.values())
        low, high, mean = min(volumes), max(volumes), sum(volumes) / len(volumes)
        if low == high:
            return f'{_formatNumber(low)} 台/時（{len(volumes)} 本とも）'
        return f'{_formatNumber(low)}-{_formatNumber(high)} 台/時（平均 {mean:.0f}，{len(volumes)} 本）'
    counts = {}
    for (intersection_id, _), template_id in values.items():
        ratio = template_ratios.get(len(input_road_orders[intersection_id]), {}).get(template_id, '?')
        counts[(template_id, ratio)] = counts.get((template_id, ratio), 0) + 1
    return ', '.join(f'{template_id} ({ratio}) ×{count}' for (template_id, ratio), count in sorted(counts.items()))


def _layoutLabel(layout_root_dir_path, layout_dir_path) -> str:
    return Path(layout_dir_path).relative_to(layout_root_dir_path).as_posix()


def _layoutDescription(layout_dir_path) -> str:
    path = Path(layout_dir_path) / 'layout.yaml'
    if not path.exists():
        return ''
    with open(path, encoding='utf-8') as f:
        return (yaml.safe_load(f) or {}).get('description', '')


def _selectLayouts(layout_root_dir_path, layout_name):
    from libs.layout import findLayoutDirPath, renamedLayoutMessage

    if layout_name is None:
        return listLayoutDirPaths(layout_root_dir_path)
    try:
        return [findLayoutDirPath(layout_root_dir_path, layout_name)]
    except FileNotFoundError:
        message = renamedLayoutMessage(layout_root_dir_path, layout_name)
        names = ', '.join(path.name for path in listLayoutDirPaths(layout_root_dir_path))
        raise DemandPatternError(message or f'レイアウト {layout_name} がありません。あるレイアウト: {names}')


def _commandList(args) -> int:
    template_ids = loadTemplateIds(args.root)
    template_ratios = loadTemplateRatios(args.root)
    for layout_dir_path in _selectLayouts(args.layout_root, args.layout):
        print(f'# {_layoutLabel(args.layout_root, layout_dir_path)}: {_layoutDescription(layout_dir_path)}')
        topology = readLayoutTopology(layout_dir_path)
        for kind in KINDS:
            print(f'  {KIND_LABELS[kind]}')
            for pattern_id in listPatternIds(layout_dir_path, kind):
                try:
                    pattern = loadPattern(layout_dir_path, kind, pattern_id)
                    values = _expand(layout_dir_path, kind, pattern, topology, template_ids)
                    summary = summarizePattern(kind, values, template_ratios, topology.input_road_orders)
                except DemandPatternError:
                    pattern, summary = {}, 'NG（check で理由を見る）'
                print(f"{pattern_id}  {summary}  {pattern.get('description', '')}")
        print()
    return 0


def _findKind(layout_dir_path, pattern_id, kind):
    kinds = [kind] if kind else [k for k in KINDS if pattern_id in listPatternIds(layout_dir_path, k)]
    if len(kinds) == 1 and pattern_id in listPatternIds(layout_dir_path, kinds[0]):
        return kinds[0]
    if len(kinds) > 1:
        raise DemandPatternError(f'{pattern_id} は流入量と右左折率の両方にあります。--kind で選んでください')
    available = '\n'.join(
        f"  {k}: {', '.join(listPatternIds(layout_dir_path, k)) or '(なし)'}" for k in KINDS
    )
    raise DemandPatternError(f'パターン {pattern_id} がありません。使えるパターン:\n{available}')


def _commandShow(args) -> int:
    layout_dir_path = _selectLayouts(args.layout_root, args.layout)[0]
    kind = _findKind(layout_dir_path, args.pattern_id, args.kind)
    pattern = loadPattern(layout_dir_path, kind, args.pattern_id)
    topology = readLayoutTopology(layout_dir_path)
    values = _expand(layout_dir_path, kind, pattern, topology, loadTemplateIds(args.root))

    print(f"# {_layoutLabel(args.layout_root, layout_dir_path)} / {kind} / {args.pattern_id}: {pattern.get('description', '')}")
    if kind == INFLOWS:
        positions = _inputRoadPositions(layout_dir_path)
        print('道路  交差点  流入道路の順番  台/時')
        for road_id, volume in sorted(values.items()):
            intersection_id, order = positions.get(road_id, ('-', '-'))
            print(f'{road_id}  {intersection_id}  {order}  {_formatNumber(volume)}')
    else:
        template_ratios = loadTemplateRatios(args.root)
        print('交差点  流入道路の順番  テンプレート  比（4 道路なら 左折:直進:右折）')
        for (intersection_id, order), template_id in sorted(values.items()):
            num_roads = len(topology.input_road_orders[intersection_id])
            print(f"{intersection_id}  {order}  {template_id}  {template_ratios.get(num_roads, {}).get(template_id, '?')}")
    return 0


def _checkPattern(layout_dir_path, kind, pattern_id, topology, template_ids) -> list[str]:
    try:
        pattern = loadPattern(layout_dir_path, kind, pattern_id)
    except (DemandPatternError, yaml.YAMLError) as error:
        return [str(error)]
    if kind == INFLOWS:
        return checkInflows(pattern, topology.entry_road_ids)
    return checkTurnRatios(pattern, topology.input_road_orders, template_ids)


def _commandCheck(args) -> int:
    template_ids = loadTemplateIds(args.root)
    failed = False
    for layout_dir_path in _selectLayouts(args.layout_root, args.layout):
        label = _layoutLabel(args.layout_root, layout_dir_path)
        topology = readLayoutTopology(layout_dir_path)
        for kind in KINDS:
            pattern_ids = listPatternIds(layout_dir_path, kind)
            if not pattern_ids:
                failed = True
                print(f'NG  {label} / {kind}: パターンが 1 つもありません')
            for pattern_id in pattern_ids:
                errors = _checkPattern(layout_dir_path, kind, pattern_id, topology, template_ids)
                failed |= bool(errors)
                print(f"{'NG' if errors else 'OK'}  {label} / {kind} / {pattern_id}")
                for error in errors:
                    print(f'      {error}')
    return 1 if failed else 0


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog='python -m libs.demand', description='需要のパターン（流入量・右左折率）を探す・見る・検査する')
    parser.add_argument('--layout-root', type=Path, default=ROOT_DIR_PATH / 'layout', help='レイアウトの置き場所（既定: layout/）')
    commands = parser.add_subparsers(dest='command', required=True)

    command = commands.add_parser('list', help='パターンの一覧と要約')
    command.add_argument('--layout', help='このレイアウトだけ')
    command.set_defaults(handler=_commandList)

    command = commands.add_parser('show', help='1 つのパターンを道路・交差点ごとの値に展開する')
    command.add_argument('layout')
    command.add_argument('pattern_id')
    command.add_argument('--kind', choices=KINDS, help='同じ ID が流入量と右左折率の両方にあるときに選ぶ')
    command.set_defaults(handler=_commandShow)

    command = commands.add_parser('check', help='すべてのパターンを検査する')
    command.add_argument('layout', nargs='?')
    command.set_defaults(handler=_commandCheck)

    # --layout-root はコマンドの後ろにも書けるようにする
    for subparser in commands.choices.values():
        subparser.add_argument('--layout-root', type=Path, default=argparse.SUPPRESS)

    args = parser.parse_args(argv)
    args.root = ROOT_DIR_PATH
    try:
        return args.handler(args)
    except DemandPatternError as error:
        print(error)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
