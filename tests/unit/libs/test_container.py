import pytest

from libs.container import Container
from tests.fakes.stubs import StubObject


@pytest.fixture
def container():
    container = Container()
    # 追加順とキーの順をわざとずらす
    for element_id, color in [(3, 'red'), (1, 'blue'), (2, 'red')]:
        container.add(StubObject(id=element_id, color=color))
    return container


def test_add_uses_id_as_key(container):
    assert container.getKeys(container_flg=True) == [3, 1, 2]


def test_add_with_explicit_element_id():
    container = Container()
    container.add(StubObject(id=1), element_id='x')
    assert container.getKeys(container_flg=True) == ['x']
    # container_flg=False は要素の id 属性を返す
    assert container.getKeys() == [1]


def test_get_keys_sorted(container):
    assert container.getKeys(sorted_flg=True) == [1, 2, 3]
    assert container.getKeys(container_flg=True, sorted_flg=True) == [1, 2, 3]


def test_count(container):
    assert container.count() == 3


def test_getitem(container):
    assert container[2].get('id') == 2


def test_get_all_keeps_insertion_order(container):
    assert [element.get('id') for element in container.getAll()] == [3, 1, 2]


def test_get_all_sorted(container):
    assert [element.get('id') for element in container.getAll(sorted_flg=True)] == [1, 2, 3]


def test_items_sorted(container):
    assert [key for key, _ in container.items(sorted_flg=True)] == [1, 2, 3]
    assert all(key == element.get('id') for key, element in container.items(sorted_flg=True))


def test_get_multi_att_values(container):
    assert container.getMultiAttValues('color') == ['red', 'blue', 'red']


def test_find_all(container):
    found = container.findAll({'color': 'red'})
    assert sorted(element.get('id') for element in found) == [2, 3]
    assert container.findAll({'color': 'green'}) == []


def test_delete(container):
    container.delete(1)
    assert container.getKeys(container_flg=True) == [3, 2]


# --- 存在しないキー（refactoring-plan.md B-5） ---------------------------------
# 以前は KeyError を握りつぶして None を返していた。原因の場所でエラーにする。

def test_getitem_missing_key_raises_key_error(container):
    with pytest.raises(KeyError, match=r"99 is not in Container \(keys: 3, 1, 2\)"):
        container[99]


def test_getitem_missing_key_shows_type_mismatch(container):
    # '3' と 3 の違いに気づけるよう，キーは repr で出す
    with pytest.raises(KeyError, match=r"'3' is not in Container"):
        container['3']


def test_getitem_missing_key_message_shows_class_name_and_limits_keys():
    class Roads(Container):
        pass

    roads = Roads()
    for element_id in range(20):
        roads.add(StubObject(id=element_id))

    with pytest.raises(KeyError) as excinfo:
        roads[99]
    message = excinfo.value.args[0]
    assert message.startswith('99 is not in Roads (keys: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, ...; 20 keys)')


def test_getitem_missing_key_in_empty_container():
    with pytest.raises(KeyError, match=r"1 is not in Container \(empty\)"):
        Container()[1]


def test_delete_missing_key_raises_key_error(container):
    with pytest.raises(KeyError, match=r"99 is not in Container"):
        container.delete(99)
    assert container.count() == 3
