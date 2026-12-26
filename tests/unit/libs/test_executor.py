import threading
import time

import pytest

from libs.executor import Executor
from tests.fakes.stubs import StubConfig, StubObject


def make_executor(max_workers):
    config = StubConfig(simulator_info={'max_workers': max_workers})
    return Executor(StubObject(config=config))


@pytest.mark.parametrize('max_workers', [1, 4])
def test_wait_completes_all_submitted_tasks(max_workers):
    executor = make_executor(max_workers)
    results = []
    lock = threading.Lock()

    def task(value):
        with lock:
            results.append(value)

    for value in range(10):
        executor.submit(task, value)
    executor.wait()

    assert sorted(results) == list(range(10))
    assert executor.futures == []
    executor.shutdown()


def test_max_workers_1_keeps_submission_order():
    executor = make_executor(1)
    results = []
    for value in range(10):
        executor.submit(results.append, value)
    executor.wait()

    assert results == list(range(10))
    executor.shutdown()


def test_wait_raises_exception_from_task():
    executor = make_executor(1)

    def fail():
        raise ValueError('boom')

    executor.submit(fail)
    with pytest.raises(ValueError, match='boom'):
        executor.wait()

    # 失敗した仕事の控えは残さない。もう一度 wait しても同じ例外は出ない
    assert executor.futures == []
    executor.wait()
    executor.shutdown()


def test_wait_finishes_remaining_tasks_before_raising():
    executor = make_executor(2)
    finished = threading.Event()

    def fail():
        raise ValueError('boom')

    def slow():
        time.sleep(0.2)
        finished.set()

    executor.submit(fail)
    executor.submit(slow)
    with pytest.raises(ValueError, match='boom'):
        executor.wait()

    # 例外を出すのは，残りの仕事が終わってから
    assert finished.is_set()
    executor.shutdown()


def test_wait_raises_first_exception_in_submission_order():
    executor = make_executor(2)

    def fail(message, delay):
        time.sleep(delay)
        raise ValueError(message)

    executor.submit(fail, 'first', 0.2)
    executor.submit(fail, 'second', 0.0)
    with pytest.raises(ValueError, match='first'):
        executor.wait()
    executor.shutdown()


class SubmitAfterIteration(list):
    """上から見終わった瞬間に，ほかのスレッドが submit したのと同じ状況を作るリスト。"""

    def __init__(self, items, on_exhausted):
        super().__init__(items)
        self.on_exhausted = on_exhausted

    def __iter__(self):
        yield from super().__iter__()
        on_exhausted, self.on_exhausted = self.on_exhausted, None
        if on_exhausted is not None:
            on_exhausted()


def test_wait_does_not_drop_task_submitted_during_wait():
    executor = make_executor(2)
    finished = threading.Event()

    def slow():
        time.sleep(0.2)
        finished.set()

    executor.submit(lambda: None)
    executor.futures = SubmitAfterIteration(executor.futures, lambda: executor.submit(slow))
    executor.wait()

    # 待っている間に積まれた仕事も待ってから戻る
    assert finished.is_set()
    assert len(executor.futures) == 0
    executor.shutdown()


def test_submit_from_worker_is_waited():
    executor = make_executor(2)
    results = []

    def child():
        time.sleep(0.1)
        results.append('child')

    def parent():
        executor.submit(child)

    executor.submit(parent)
    executor.wait()

    assert results == ['child']
    executor.shutdown()


def test_wait_from_worker_raises_instead_of_deadlock():
    executor = make_executor(2)
    errors = []

    def nested():
        try:
            executor.wait()
        except RuntimeError as error:
            errors.append(error)

    executor.submit(nested)
    executor.wait()

    assert len(errors) == 1
    assert 'worker' in str(errors[0])
    executor.shutdown()


def test_shutdown_waits_for_tasks():
    executor = make_executor(2)
    results = []
    lock = threading.Lock()

    def task(value):
        with lock:
            results.append(value)

    for value in range(5):
        executor.submit(task, value)
    executor.shutdown()

    assert sorted(results) == list(range(5))
    with pytest.raises(RuntimeError):
        executor.submit(task, 99)
