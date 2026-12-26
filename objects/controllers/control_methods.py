"""制御手法（simulator.control_method）ごとの違いをまとめた表。

制御手法を足すときは CONTROL_METHODS に 1 行足す。
"""
from dataclasses import dataclass
from typing import Callable

from libs.errors import ErrorCode


def _drlFutureSteps(config):
    # +1 は現在のフェーズを含むため
    return config.get('drl_info')['duration_steps'] + 1


def _mpcFutureSteps(config):
    mpc_info = config.get('mpc_info')
    return mpc_info['remained_steps'] + mpc_info['utilize_steps']


def _scootFutureSteps(config):
    # ScootController は 1 ステップずつフェーズを渡す
    return 2


def _scootLegacyFutureSteps(config):
    limits = config.get('scoot_legacy_info')['limits']
    return limits['cycle']['max'] - 3 * limits['split']['min']


def _maxPressureFutureSteps(config):
    return config.get('max_pressure_info')['decision_steps'] + 1


# --- 制御器の生成（Network._initControllers から呼ぶ） ---
# 制御器のモジュールは torch などを読むので，ここでは関数の中で import する（循環 import も避ける）。

def _buildDrlControllers(network):
    from objects.controllers.drl.local_agents import LocalAgents
    from objects.controllers.drl.master_agents import MasterAgents

    network.master_agents = MasterAgents(network, network.vissim.device)
    network.local_agents = LocalAgents.fromNetwork(network, network.vissim.device)


def _buildMpcControllers(network):
    from objects.controllers.bc.bc_buffers import BcBuffers
    from objects.controllers.mpc.mpc_controllers import MpcControllers

    network.mpc_controllers = MpcControllers.fromNetwork(network)

    # 行動クローンのデータ集めをする場合はBCバッファを初期化
    bc_buffer_info = network.config.get('mpc_info')['bc_buffer']
    network.bc_flg = bc_buffer_info['flg']
    if network.bc_flg:
        network.bc_buffers = BcBuffers(network)


def _buildBcAgent(network):
    import torch

    from objects.controllers.bc.bc_agent import BcAgent

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    network.bc_agent = BcAgent(network, device)


def _buildScootControllers(network):
    from objects.controllers.scoot.scoot_controllers import ScootControllers

    network.scoot_controllers = ScootControllers(network)


def _buildScootLegacyControllers(network):
    from objects.controllers.scoot_legacy.scoot_legacy_controllers import ScootLegacyControllers

    network.scoot_legacy_controllers = ScootLegacyControllers(network)


def _buildMaxPressureControllers(network):
    from objects.controllers.max_pressure.max_pressure_controllers import MaxPressureControllers

    network.max_pressure_controllers = MaxPressureControllers(network)


# --- 計算時間の記録の取得元（交差点 id → DataFrame） ---

def _mpcCalcTimeRecords(network):
    network.mpc_controllers.sync('dataframe')
    return {
        intersection.get('id'): intersection.mpc_controller.get('record_df')
        for intersection in network.intersections.getAll()
    }


def _drlCalcTimeRecords(network):
    network.local_agents.sync(type='dataframe')
    return {
        intersection.get('id'): intersection.local_agent.get('calc_time_record_df')
        for intersection in network.intersections.getAll()
    }


def _bcCalcTimeRecords(network):
    # bc は計算時間を記録する手法としているが，取得元がない（以前から NotImplementedError）
    raise NotImplementedError("Not supported control method: bc")


@dataclass(frozen=True)
class ControlMethod:
    name: str
    # 信号の予定（SignalController.future_phase_ids / SignalGroup.future_signal_colors）の長さ
    future_steps: Callable
    # エピソードごとに None に戻す制御器の属性。None はリセットに対応していない手法
    intersection_controller_attrs: tuple | None
    signal_controller_controller_attrs: tuple | None
    # 制御器を作って network に持たせる
    build_controllers: Callable
    # Simulation のエピソードの実行関数の名前と，失敗したときのエラーコード・メッセージ
    runner: str
    run_error: tuple
    # 計算時間（calc_time.parquet）の記録を交差点 id → DataFrame で返す。None は記録しない手法
    calc_time_source: Callable | None
    # 学習する手法か。drl_info を読む，train のときシードを乱数にしてモデルを保存する，
    # master_agents.finish_flg でも終わる，開始時にシミュレーション id を表示する
    learns: bool = False
    # 報酬の記録を作り，交差点ごとの評価指標（intersections.parquet）に足すか
    records_reward: bool = False

    @property
    def records_calc_time(self):
        return self.calc_time_source is not None


CONTROL_METHODS = {
    method.name: method for method in [
        ControlMethod(
            name='drl',
            future_steps=_drlFutureSteps,
            # master_agent が残っていると MasterAgents がこの交差点を割り当て済みと判定する
            intersection_controller_attrs=('master_agent', 'local_agent'),
            signal_controller_controller_attrs=('local_agent',),
            build_controllers=_buildDrlControllers,
            runner='_runApex',
            run_error=(ErrorCode.DRL_RUN, 'Ape-X DRL episode failed'),
            calc_time_source=_drlCalcTimeRecords,
            learns=True,
            records_reward=True,
        ),
        ControlMethod(
            name='mpc',
            future_steps=_mpcFutureSteps,
            intersection_controller_attrs=('mpc_controller',),
            signal_controller_controller_attrs=('mpc_controller',),
            build_controllers=_buildMpcControllers,
            runner='_runMpc',
            run_error=(ErrorCode.MPC_RUN, 'MPC episode failed'),
            calc_time_source=_mpcCalcTimeRecords,
        ),
        # 行動クローン。Config では受け付けないが，コードは残す（refactoring-plan.md B-6）
        ControlMethod(
            name='bc',
            future_steps=_drlFutureSteps,
            intersection_controller_attrs=None,
            signal_controller_controller_attrs=None,
            build_controllers=_buildBcAgent,
            runner='_runBc',
            run_error=(ErrorCode.BC_RUN, 'Behavior cloning episode failed'),
            calc_time_source=_bcCalcTimeRecords,
        ),
        ControlMethod(
            name='scoot',
            future_steps=_scootFutureSteps,
            intersection_controller_attrs=('scoot_controller',),
            signal_controller_controller_attrs=('scoot_controller',),
            build_controllers=_buildScootControllers,
            runner='_runScoot',
            run_error=(ErrorCode.SCOOT_RUN, 'SCOOT episode failed'),
            calc_time_source=None,
        ),
        ControlMethod(
            name='scoot_legacy',
            future_steps=_scootLegacyFutureSteps,
            intersection_controller_attrs=('scoot_legacy_controller',),
            signal_controller_controller_attrs=('scoot_legacy_controller',),
            build_controllers=_buildScootLegacyControllers,
            runner='_runScootLegacy',
            run_error=(ErrorCode.SCOOT_LEGACY_RUN, 'Legacy SCOOT episode failed'),
            calc_time_source=None,
        ),
        ControlMethod(
            name='max_pressure',
            future_steps=_maxPressureFutureSteps,
            intersection_controller_attrs=('max_pressure_controller',),
            signal_controller_controller_attrs=('max_pressure_controller',),
            build_controllers=_buildMaxPressureControllers,
            runner='_runMaxPressure',
            run_error=(ErrorCode.MAX_PRESSURE_RUN, 'Max-pressure episode failed'),
            calc_time_source=None,
        ),
    ]
}


def getControlMethod(name):
    try:
        return CONTROL_METHODS[name]
    except KeyError:
        raise NotImplementedError(f"Not supported control method: {name}") from None


def checkDrlFramework(config):
    """drl のとき，drl_info の framework が実装のあるもの（apex）かを確かめる。"""
    if config.get('simulator_info')['control_method'] != 'drl':
        return
    framework = config.get('drl_info')['framework']['type']
    if framework != 'apex':
        raise NotImplementedError(f"Not supported DRL framework: {framework}")


def getFutureSteps(config):
    """信号の予定を何ステップ分持つか（deque の maxlen）。"""
    name = config.get('simulator_info')['control_method']
    return getControlMethod(name).future_steps(config)


def resetControllerAttrs(element, network, scope):
    """element（交差点または信号制御器）が持つ制御器への参照を None に戻す。

    scope: 'intersection' / 'signal_controller'
    """
    name = network.get('control_method')
    method = getControlMethod(name)
    attrs = getattr(method, f'{scope}_controller_attrs')
    if attrs is None:
        raise NotImplementedError(f"Not supported control_method: {name}")

    for attr in attrs:
        setattr(element, attr, None)
