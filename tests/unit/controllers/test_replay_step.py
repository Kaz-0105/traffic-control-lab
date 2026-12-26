"""記録した値を再生して，制御器のステップを Vissim なしで回す特性テスト。

Simulation._runMaxPressure / _runMpc と同じ順（Network.update() → 制御器の update()
→ 信号を Vissim に送る → 1 ステップ進める）で回し，選ばれたフェーズと送った信号を記録する。
再生データは今は合成のもの（tests/helpers/make_replay_fixture.py）。研究室で記録したら足す。
"""
from tests.fakes.replay import advanceTo, load_replay_fixture, make_replay_network

REPLAY_NAME = '1-4-1-synthetic'


def run_replay(network, replay, update_controllers, describe):
    """記録の全ステップを回し，ステップごとに describe(network) と Vissim に送った信号を返す。"""
    port = network.vissim.simulator_port
    simulation = network.simulation
    records = []
    for step in replay['steps']:
        advanceTo(network, step['time'])
        network.update()
        update_controllers()

        port.signal_states.clear()
        network.signal_controllers.setNextPhaseToVissim()
        records.append({
            'time': simulation.get('current_time'),
            **describe(network),
            'signal_states': [[signal_group_com.attributes['No'], state] for signal_group_com, state in port.signal_states],
        })
    return records


def test_max_pressure_steps(snapshot):
    replay = load_replay_fixture(REPLAY_NAME)
    network = make_replay_network(replay, control_method='max_pressure')
    # decision_steps を短くして，5 ステップの間にフェーズを選び直させる
    network.config.set('max_pressure_info', {'decision_steps': 2, 'count_type': 'all', 'phases': {'4-road': 4}})
    network.buildTopology()
    network._initControllers()
    controllers = network.max_pressure_controllers

    def describe(network):
        return {
            str(controller.get('id')): {
                'phase_pressure_map': {str(phase_id): pressure for phase_id, pressure in controller.get('phase_pressure_map').items()},
                'current_phase_id': controller.signal_controller.get('current_phase_id'),
            }
            for controller in controllers.getAll()
        }

    records = run_replay(network, replay, controllers.update, describe)
    snapshot.assert_match('replay_step_max_pressure_1-4-1-synthetic', records)


# config.yaml の mpc と同じ値（実験で使う NewMpcController: waiting_vehicles の definition 4）
MPC_INFO = {
    'horizon': 5,
    'utilize_steps': 2,
    'remained_steps': 2,
    'min_successive_steps': 4,
    'num_max_changes': 1,
    'branch_gap': -3,
    'bc_buffer': {'flg': False},
    'phases': {'4-road': 4},
    'objective_function': {
        'type': 'waiting_vehicles',
        'waiting_vehicles': {
            'definition': 4,
            'range_type': 'separate',
            'queue_measurement': {'type': 'ema', 'ema': {'alpha': 0.3}},
            'leader_detection': {'type': 'multiple'},
        },
        'signal_change': {'type': 'global', 'weight': 12},
    },
}


def test_mpc_steps(snapshot):
    replay = load_replay_fixture(REPLAY_NAME)
    network = make_replay_network(replay, control_method='mpc')
    network.config.set('mpc_info', MPC_INFO)
    network.config.get('simulator_info')['time_step'] = replay['time_step']
    network.config.set('save_info', {'common': {'performance_metrics': {'calc_time': False}}})
    network.buildTopology()
    network._initControllers()
    controllers = network.mpc_controllers

    def describe(network):
        return {
            str(controller.intersection.get('id')): {
                'current_phase_id': controller.signal_controller.get('current_phase_id'),
                'future_phase_ids': [int(phase_id) for phase_id in controller.signal_controller.get('future_phase_ids')],
                # 最適化の解は 1e-14 程度の誤差を含むので丸める（ソルバーの版で変わらないように）
                'phi_record': [round(float(phi), 6) + 0.0 for phi in controller.get('phi_record')],
            }
            for controller in controllers.getAll()
        }

    records = run_replay(network, replay, controllers.optimize, describe)
    snapshot.assert_match('replay_step_mpc_1-4-1-synthetic', records)
