"""`layout/` 以下のレイアウトのディレクトリを扱う関数。

レイアウトは `layout/<グループ>/<layout_name>/` に置く（グループは isolated / connected）。
`config.yaml` ではグループを書かず `layout_name` だけを指定し，ここで名前から探す。
`layout/legacy/` は今のコードで読めない旧形式なので探さない。
"""
from pathlib import Path

import yaml

# レイアウトのディレクトリであることを示すファイル
LAYOUT_MARKER_FILE_NAME = 'roads.csv'

# Vissim のファイル（network.inpx など）と Vissim の出力（*.err など）を置くディレクトリ
VISSIM_DIR_NAME = 'vissim'

# 今のコードで読めない旧形式のレイアウトを置くディレクトリ（探さない）
LEGACY_DIR_NAME = 'legacy'

# 古いレイアウト名 -> 新しいレイアウト名と右左折率のパターン（layout/renames.yaml）
RENAMES_FILE_NAME = 'renames.yaml'


def findLayoutDirPath(layout_root_dir_path: Path, layout_name: str) -> Path:
    """`layout_root_dir_path` 以下から，名前が `layout_name` のレイアウトのディレクトリを探す。"""
    layout_root_dir_path = Path(layout_root_dir_path)
    candidates = sorted(
        marker_path.parent
        for marker_path in layout_root_dir_path.rglob(LAYOUT_MARKER_FILE_NAME)
        if marker_path.parent.name == layout_name
        and LEGACY_DIR_NAME not in marker_path.relative_to(layout_root_dir_path).parts
    )

    if len(candidates) == 0:
        raise FileNotFoundError(f"Layout not found: {layout_name} (under {layout_root_dir_path})")
    if len(candidates) > 1:
        raise ValueError(f"Layout name is ambiguous: {layout_name} ({', '.join(str(path) for path in candidates)})")
    return candidates[0]


def getVissimFilePathMap(layout_dir_path: Path) -> dict:
    """レイアウトの Vissim のファイル（ネットワークと画面レイアウト）のパス。"""
    vissim_dir_path = Path(layout_dir_path) / VISSIM_DIR_NAME
    return {
        'inpx': vissim_dir_path / 'network.inpx',
        'layx': vissim_dir_path / 'network.layx',
    }


def loadLayoutRenames(layout_root_dir_path: Path) -> dict:
    """古いレイアウト名 -> {'layout': 新しいレイアウト名, 'turn_ratio': 右左折率のパターン}。表がなければ空。"""
    path = Path(layout_root_dir_path) / RENAMES_FILE_NAME
    if not path.exists():
        return {}
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def renamedLayoutMessage(layout_root_dir_path: Path, layout_name: str):
    """名前の変わった古いレイアウト名なら，書き換え方の案内。そうでなければ None。"""
    rename = loadLayoutRenames(layout_root_dir_path).get(layout_name)
    if rename is None or rename['layout'] == layout_name:
        return None
    return (
        f"レイアウト {layout_name} は名前が変わりました（右左折率はレイアウトとは別に指定します）。"
        f"config.yaml の experiment を layout: {rename['layout']}, turn_ratio: {rename['turn_ratio']} に書き換えてください"
        f"（{RENAMES_FILE_NAME}）。過去の結果は uv run python -m libs.result_migration で新しい名前に移せます。"
    )
