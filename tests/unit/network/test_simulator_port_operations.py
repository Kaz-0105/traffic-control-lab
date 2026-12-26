"""VissimComAdapter の意味で呼ぶ操作が，以前と同じ COM の呼び出しになることのテスト。

M1（docs/design/sumo-backend.md）で呼び出し元から Vissim の属性名を外したので，
属性名・順序・回数が変わっていないことをここで固定する。
"""
from unittest.mock import Mock, call

from objects.simulator.simulator_port import VEHICLE_COLUMNS, VISSIM_VEHICLE_ATTRIBUTES, VissimComAdapter


def test_vehicle_columns_follow_vissim_attributes():
    assert len(VEHICLE_COLUMNS) == len(VISSIM_VEHICLE_ATTRIBUTES)
    assert dict(zip(VISSIM_VEHICLE_ATTRIBUTES, VEHICLE_COLUMNS)) == {
        'No': 'id', 'Pos': 'position', 'Length': 'length', 'InQueue': 'in_queue', 'Speed': 'speed',
        'Lane': 'lane_id', 'VehRoutSta': 'vehicle_route', 'NextLink': 'next_link_id',
    }


def test_read_all_vehicles_reads_all_attributes_in_one_call():
    net = Mock()
    net.Vehicles.GetMultipleAttributes.return_value = ((1, 2.0, 4.5, False, 30.0, '5-1', None, None),)

    rows = VissimComAdapter(Mock()).read_all_vehicles(net)

    net.Vehicles.GetMultipleAttributes.assert_called_once_with(VISSIM_VEHICLE_ATTRIBUTES)
    assert rows == net.Vehicles.GetMultipleAttributes.return_value


def test_measurements_are_read_with_vissim_attributes():
    adapter = VissimComAdapter(Mock())
    collection = Mock()

    adapter.read_queue_lengths(collection)
    adapter.read_delays(collection)
    adapter.read_detector_counts(collection)

    assert collection.GetMultipleAttributes.call_args_list == [
        call(('No', 'QLen(Current, Last)')),
        call(('No', 'VehDelay(Current, Last, All)')),
        call(('No', 'Vehs(Current, Last, All)')),
    ]


def test_apply_demand_writes_inputs_then_routes():
    log = []
    adapter = VissimComAdapter(Mock())

    def target(name):
        return Mock(SetAttValue=lambda attribute, value: log.append((name, attribute, value)))

    adapter.apply_demand(
        [(target('input1'), 800), (target('input2'), 500)],
        [(target('route1'), 3), (target('route2'), 1)],
    )

    assert log == [
        ('input1', 'Volume(1)', 800), ('input2', 'Volume(1)', 500),
        ('route1', 'RelFlow(1)', 3), ('route2', 'RelFlow(1)', 1),
    ]


def test_set_signal_group_state_writes_sigstate():
    signal_group = Mock()

    VissimComAdapter(Mock()).set_signal_group_state(signal_group, 3)

    signal_group.SetAttValue.assert_called_once_with('SigState', 3)


def test_start_episode_sets_run_and_evaluation():
    com = Mock()
    com.Net.SimulationRuns.GetMultipleAttributes.return_value = ()

    VissimComAdapter(com).start_episode(seed=7, duration=502, time_step=2)

    assert call('RandSeed', 7) in com.Simulation.SetAttValue.call_args_list
    assert call('SimPeriod', 502) in com.Simulation.SetAttValue.call_args_list
    for prefix in ('Delays', 'Queues', 'DataColl'):
        assert call(f'{prefix}ToTime', 502) in com.Evaluation.SetAttValue.call_args_list
        assert call(f'{prefix}Interval', 2) in com.Evaluation.SetAttValue.call_args_list
