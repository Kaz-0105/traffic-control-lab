"""`libs.layout` のテスト。layout_name から `layout/` 以下のディレクトリを探す。"""
import pytest

from libs.layout import LEGACY_DIR_NAME, findLayoutDirPath, getVissimFilePathMap, renamedLayoutMessage


def make_layout(root, *parts):
    layout_dir_path = root.joinpath(*parts)
    layout_dir_path.mkdir(parents=True)
    (layout_dir_path / 'roads.csv').write_text('id,max_speed,type\n')
    return layout_dir_path


def test_finds_layout_in_group_dir(tmp_path):
    expected = make_layout(tmp_path, '9-intersections', '9-4-1-c-3-sb')

    assert findLayoutDirPath(tmp_path, '9-4-1-c-3-sb') == expected


def test_finds_layout_directly_under_root(tmp_path):
    expected = make_layout(tmp_path, '7-4-1')

    assert findLayoutDirPath(tmp_path, '7-4-1') == expected


def test_does_not_match_name_prefix(tmp_path):
    make_layout(tmp_path, '9-intersections', '9-4-1-c-3-sb')
    expected = make_layout(tmp_path, '9-intersections', '9-4-1-c-3')

    assert findLayoutDirPath(tmp_path, '9-4-1-c-3') == expected


def test_ignores_dir_without_roads_csv(tmp_path):
    (tmp_path / 'other' / '9-4-1').mkdir(parents=True)
    expected = make_layout(tmp_path, 'connected', '9-4-1')

    assert findLayoutDirPath(tmp_path, '9-4-1') == expected


def test_ignores_legacy_layouts(tmp_path):
    # legacy/ は今のコードで読めない旧形式なので探さない（同じ名前があってもぶつからない）
    make_layout(tmp_path, LEGACY_DIR_NAME, '9-4-1')
    expected = make_layout(tmp_path, 'connected', '9-4-1')

    assert findLayoutDirPath(tmp_path, '9-4-1') == expected


def test_legacy_layout_alone_is_not_found(tmp_path):
    make_layout(tmp_path, LEGACY_DIR_NAME, '9-4-1')

    with pytest.raises(FileNotFoundError, match='9-4-1'):
        findLayoutDirPath(tmp_path, '9-4-1')


def write_renames(root):
    (root / 'renames.yaml').write_text(
        '9-4-1-c-3-sb: {layout: 9-4-1-short-branch, turn_ratio: all_3}\n'
        '7-4-1: {layout: 7-4-1, turn_ratio: per_intersection_1-7}\n',
        encoding='utf-8',
    )


def test_renamed_layout_message_tells_new_names(tmp_path):
    write_renames(tmp_path)

    message = renamedLayoutMessage(tmp_path, '9-4-1-c-3-sb')

    assert 'layout: 9-4-1-short-branch' in message
    assert 'turn_ratio: all_3' in message


@pytest.mark.parametrize('layout_name', ['7-4-1', '9-4-1'])
def test_renamed_layout_message_is_none_for_current_names(tmp_path, layout_name):
    # 7-4-1 は名前が変わらない（右左折率の段を足すために表にあるだけ）
    write_renames(tmp_path)

    assert renamedLayoutMessage(tmp_path, layout_name) is None


def test_renamed_layout_message_without_table(tmp_path):
    assert renamedLayoutMessage(tmp_path, '9-4-1-c-3') is None


def test_raises_when_not_found(tmp_path):
    make_layout(tmp_path, '7-intersections', '7-4-1')

    with pytest.raises(FileNotFoundError, match='9-4-1'):
        findLayoutDirPath(tmp_path, '9-4-1')


def test_raises_when_name_is_ambiguous(tmp_path):
    make_layout(tmp_path, 'a', '7-4-1')
    make_layout(tmp_path, 'b', '7-4-1')

    with pytest.raises(ValueError, match='7-4-1'):
        findLayoutDirPath(tmp_path, '7-4-1')


def test_vissim_files_are_in_vissim_dir(tmp_path):
    layout_dir_path = make_layout(tmp_path, '7-intersections', '7-4-1')

    assert getVissimFilePathMap(layout_dir_path) == {
        'inpx': layout_dir_path / 'vissim' / 'network.inpx',
        'layx': layout_dir_path / 'vissim' / 'network.layx',
    }


def test_repository_layouts_are_unique_and_have_vissim_files():
    """リポジトリの layout/ で，どのレイアウトも名前で一意に見つかり，Vissim のファイルが vissim/ にある。"""
    from pathlib import Path

    layout_root_dir_path = Path(__file__).resolve().parents[3] / 'layout'
    layout_dir_paths = [
        path.parent for path in layout_root_dir_path.rglob('roads.csv')
        if LEGACY_DIR_NAME not in path.relative_to(layout_root_dir_path).parts
    ]
    assert layout_dir_paths

    for layout_dir_path in layout_dir_paths:
        assert findLayoutDirPath(layout_root_dir_path, layout_dir_path.name) == layout_dir_path
        for file_path in getVissimFilePathMap(layout_dir_path).values():
            assert file_path.exists(), file_path
