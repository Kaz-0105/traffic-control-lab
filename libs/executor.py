from concurrent.futures import ThreadPoolExecutor
import logging
import threading
from libs.common import Common
from libs.errors import ErrorCode, coded_call


logger = logging.getLogger(__name__)

class Executor(Common):
    def __init__(self, vissim):
        # 継承
        super().__init__()

        # 設定オブジェクトを取得
        self.vissim = vissim
        self.config = vissim.config

        # スレッドプールを初期化
        simulator_info = self.config.get('simulator_info')
        self.object = ThreadPoolExecutor(max_workers = simulator_info['max_workers'])

        # 稼働中のfutureオブジェクトを格納する配列を初期化（出し入れは _lock の中で行う）
        self.futures = []
        self._lock = threading.Lock()

        # 作業員のスレッドの印。作業員の中から wait() を呼ぶと自分の終わりを待って止まるため，エラーにする
        self._worker_state = threading.local()

    def submit(self, func, *args):
        # スレッドプールにタスクを追加
        task_name = getattr(func, '__qualname__', repr(func))

        def run_task():
            self._worker_state.in_worker = True
            try:
                return func(*args)
            except Exception:
                logger.exception('[%s] Background task failed: %s', ErrorCode.ASYNC_TASK, task_name)
                raise
            finally:
                self._worker_state.in_worker = False

        with self._lock:
            future = coded_call(ErrorCode.ASYNC_SUBMIT, f'Could not submit background task: {task_name}', self.object.submit, run_task)
            self.futures.append(future)
    
    def wait(self):
        """積まれた仕事がなくなるまで待つ。

        待っている間に積まれた仕事も待つ。仕事が失敗しても残りの仕事の終わりを待ち，
        控えを空にしてから，積まれた順で最初の例外を出す。
        """
        if getattr(self._worker_state, 'in_worker', False):
            raise RuntimeError(f'[{ErrorCode.ASYNC_WAIT}] Executor.wait() cannot be called from a worker thread: it would wait for its own task and never return')

        first_error = None
        while True:
            # 取り出しと空にするのを同時に行い，その間に積まれた控えが消えないようにする
            with self._lock:
                futures, self.futures = self.futures, []
            if not futures:
                break

            for future in futures:
                try:
                    future.result()
                except Exception as error:
                    logger.exception('[%s] Background task completion failed', ErrorCode.ASYNC_WAIT)
                    if first_error is None:
                        first_error = error

        if first_error is not None:
            raise first_error

    def shutdown(self):
        # 全てのタスクが完了するまで待機
        self.wait()

        # スレッドプールをシャットダウン
        self.object.shutdown(wait = True)

        return
