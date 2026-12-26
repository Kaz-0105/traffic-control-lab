import numpy as np
import pytest

from tests.helpers.snapshot import Snapshot, SnapshotMismatch


def test_missing_snapshot_is_written_and_fails(tmp_path):
    with pytest.raises(SnapshotMismatch):
        Snapshot(tmp_path, update=False).assert_match('value', {'a': 1.0})

    assert (tmp_path / 'value.json').exists()
    Snapshot(tmp_path, update=False).assert_match('value', {'a': 1.0})


@pytest.mark.parametrize('saved, changed', [
    ({'a': 1.0, 'b': [1, 2]}, {'a': 1.1, 'b': [1, 2]}),
    ({'a': 1.0, 'b': [1, 2]}, {'a': 1.0, 'b': [1, 2, 3]}),
    ({'a': 1.0}, {'a': 1.0, 'b': 2}),
    ({'a': True}, {'a': False}),
    (np.eye(3), np.eye(3) * 2),
    ({'A': np.eye(2), 'B': np.zeros(2)}, {'A': np.eye(2), 'B': np.ones(2)}),
    ({'A': np.eye(2)}, {'A': np.eye(3)}),
])
def test_changed_value_fails(tmp_path, saved, changed):
    Snapshot(tmp_path, update=True).assert_match('value', saved)

    with pytest.raises(AssertionError):
        Snapshot(tmp_path, update=False).assert_match('value', changed)


def test_tiny_float_difference_passes(tmp_path):
    Snapshot(tmp_path, update=True).assert_match('value', {'x': 0.1 + 0.2, 'm': np.array([0.1 + 0.2])})
    Snapshot(tmp_path, update=False).assert_match('value', {'x': 0.3, 'm': np.array([0.3])})


def test_update_overwrites_snapshot(tmp_path):
    Snapshot(tmp_path, update=True).assert_match('value', 1.0)
    Snapshot(tmp_path, update=True).assert_match('value', 2.0)

    Snapshot(tmp_path, update=False).assert_match('value', 2.0)


def test_dict_keys_and_tuples_are_stored_as_json(tmp_path):
    Snapshot(tmp_path, update=True).assert_match('value', {1: (1, 2), (2, 3): np.int64(4)})
    Snapshot(tmp_path, update=False).assert_match('value', {'1': [1, 2], '(2, 3)': 4})


@pytest.mark.parametrize('saved', [np.array([1.0]), [1.0]])
def test_tolerance_can_be_loosened_per_call(tmp_path, saved):
    Snapshot(tmp_path, update=True).assert_match('values', saved)
    changed = saved * (1 + 1e-7) if isinstance(saved, np.ndarray) else [1.0 + 1e-7]
    snapshot = Snapshot(tmp_path, update=False)

    with pytest.raises(AssertionError):
        snapshot.assert_match('values', changed)
    snapshot.assert_match('values', changed, rel_tol=1e-5)


def test_numbers_in_text_are_compared_with_tolerance(tmp_path):
    Snapshot(tmp_path, update=True).assert_match('lines', ['layer 1: weight = 1223.762'])
    snapshot = Snapshot(tmp_path, update=False)
    changed = ['layer 1: weight = 1223.761']

    with pytest.raises(AssertionError):
        snapshot.assert_match('lines', changed, rel_tol=1e-5)
    snapshot.assert_match('lines', changed, rel_tol=1e-5, numbers_in_text=True)


@pytest.mark.parametrize('changed', [
    'layer 1: weight = 1224.762',
    'layer 2: weight = 1223.762',
    'layer 1: bias = 1223.762',
    'layer 1: weight = 1223.762, 1.0',
])
def test_numbers_in_text_still_detects_changes(tmp_path, changed):
    Snapshot(tmp_path, update=True).assert_match('lines', ['layer 1: weight = 1223.762'])

    with pytest.raises(AssertionError):
        Snapshot(tmp_path, update=False).assert_match('lines', [changed], rel_tol=1e-5, numbers_in_text=True)
