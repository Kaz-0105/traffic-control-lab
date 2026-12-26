"""Vissim で 1 エピソードを回し，Network.update() が毎ステップ読む値を再生データとして書き出す。Vissim が必要。

書き出した JSON は tests/fakes/replay.py の ReplayAdapter で再生し，
制御器のステップを Vissim なしでテストするのに使う（tests/unit/controllers/test_replay_step.py）。

使い方:
    uv run python -m tests.helpers.record_vissim_steps <レイアウト> <流入> <制御手法> <秒数> [名前]
    例: uv run python -m tests.helpers.record_vissim_steps 1-4-1 balanced_800 max_pressure 60
出力先: tests/fixtures/replay/<レイアウト>-<名前>.json（名前の既定は <流入>-<制御手法>）

設定・レイアウト・結果は一時ディレクトリに作るので，config.yaml・layout/・data/ は変わらない。
記録するのは最初のエピソードだけ。値は COM が返したまま（型も変えずに）保存する。
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import yaml

from libs.demand import TURN_RATIOS, onlyPatternId
from tests.fakes.replay import REPLAY_DIR_PATH, STEP_READ_MAP

ROOT_DIR_PATH = Path(__file__).resolve().parents[2]
STEP_KEYS = ('vehicles', 'queue_lengths', 'delays', 'detector_counts')
# DRL は学習済みモデルとエピソードの繰り返しが要るので記録しない
METHODS = ('mpc', 'scoot', 'scoot_legacy', 'max_pressure')


class StepRecorder:
    """時刻ごとに，毎ステップの 4 種類の読み取りの値をためる。"""

    def __init__(self, layout_name, time_step):
        self.layout_name = layout_name
        self.time_step = time_step
        self.step_map = {}

    def record(self, time, key, rows):
        step = self.step_map.setdefault(time, {'time': time})
        step[key] = [list(row) for row in rows]

    def toReplay(self):
        steps = []
        for time in sorted(self.step_map):
            step = self.step_map[time]
            missing_keys = [key for key in STEP_KEYS if key not in step]
            if missing_keys:
                raise ValueError(f"Step at time {time} has no {missing_keys}")
            steps.append({'time': time, **{key: step[key] for key in STEP_KEYS}})
        return {'layout_name': self.layout_name, 'time_step': self.time_step, 'steps': steps}


def makeRecordingAdapterClass(adapter_class, recorder):
    """adapter_class の読み取りをそのまま返しつつ，毎ステップの値を recorder にためるクラスを作る。

    Vissim では VissimComAdapter を，テストでは ReplayAdapter を包む。
    最初の stop()（エピソードの終わり）のあとは記録しない。
    """

    class RecordingAdapter(adapter_class):
        recording_time = 0
        recording_done = False

        def run_until(self, simulation_time):
            super().run_until(simulation_time)
            self.recording_time = simulation_time

        def stop(self):
            super().stop()
            self.recording_done = True

        def _record(self, method_name, rows):
            if not self.recording_done:
                recorder.record(self.recording_time, STEP_READ_MAP[method_name], rows)
            return rows

        def read_all_vehicles(self, net):
            return self._record('read_all_vehicles', super().read_all_vehicles(net))

        def read_queue_lengths(self, queue_counters):
            return self._record('read_queue_lengths', super().read_queue_lengths(queue_counters))

        def read_delays(self, delay_measurements):
            return self._record('read_delays', super().read_delays(delay_measurements))

        def read_detector_counts(self, data_collection_measurements):
            return self._record('read_detector_counts', super().read_detector_counts(data_collection_measurements))

    return RecordingAdapter


def writeReplay(replay, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(replay, f, ensure_ascii=False, indent=1)
        f.write('\n')


def _makeRoot(root_dir_path, layout_name, inflow_name, method, seconds):
    """一時ディレクトリに config/ と layout/ を作る（tests/vissim/test_smoke.py と同じ作り方）。"""
    config_dir_path = root_dir_path / 'config'
    shutil.copytree(ROOT_DIR_PATH / 'config' / 'meta', config_dir_path / 'meta')

    layout_dir_path = next(path for path in (ROOT_DIR_PATH / 'layout').glob(f'*/{layout_name}') if path.is_dir())
    config = yaml.safe_load((ROOT_DIR_PATH / 'config' / 'config.yaml').read_text(encoding='utf-8'))
    config['experiment']['layout'] = layout_name
    config['experiment']['inflow'] = inflow_name
    # 右左折率は，レイアウトにある 1 つだけのパターン（2 つ以上あるレイアウトはまだ記録しない）
    config['experiment']['turn_ratio'] = onlyPatternId(layout_dir_path, TURN_RATIOS)
    config['simulation']['duration_seconds'] = seconds
    config['simulation']['runtime']['config_reload_enabled'] = False
    config['controller']['type'] = method
    (config_dir_path / 'config.yaml').write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding='utf-8',
    )

    shutil.copytree(
        layout_dir_path,
        root_dir_path / 'layout' / layout_dir_path.parent.name / layout_name,
        ignore=shutil.ignore_patterns('*.results', 'simulator_*', '*.err'),
    )
    return config['simulation']['time_step_seconds']


def main(layout_name, inflow_name, method, seconds, name=None):
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, not {method}")
    name = name or f"{inflow_name}-{method}"

    import objects.simulator.vissim as vissim_module
    from objects.simulator.simulator_port import VissimComAdapter

    with tempfile.TemporaryDirectory() as tmp_dir:
        root_dir_path = Path(tmp_dir)
        time_step = _makeRoot(root_dir_path, layout_name, inflow_name, method, int(seconds))
        recorder = StepRecorder(layout_name=layout_name, time_step=time_step)

        # Vissim が作るポートを，記録するものに差し替える
        vissim_module.VissimComAdapter = makeRecordingAdapterClass(VissimComAdapter, recorder)
        vissim_module.Vissim(root_dir_path).run()

    output_path = REPLAY_DIR_PATH / f"{layout_name}-{name}.json"
    writeReplay(recorder.toReplay(), output_path)
    print(f"saved: {output_path}")


if __name__ == '__main__':
    main(*sys.argv[1:])
