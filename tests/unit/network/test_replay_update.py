"""記録した値を再生して，Network.update()（車両・待ち行列長・遅れ・通過台数の取り込み）を Vissim なしで回すテスト。"""
import math

import pytest

from tests.fakes.replay import STEP_READ_MAP, advanceTo, load_replay_fixture, make_replay_network

REPLAY_NAME = '1-4-1-synthetic'


@pytest.fixture
def replay():
    return load_replay_fixture(REPLAY_NAME)


@pytest.fixture
def network(replay):
    network = make_replay_network(replay, control_method='max_pressure')
    network.buildTopology()
    return network


def test_update_takes_values_of_each_step(network, replay):
    for step in replay['steps']:
        advanceTo(network, step['time'])
        network.update()

        vehicle_count_map = {}
        for row in step['vehicles']:
            link_id = int(row[5].split('-')[0])
            vehicle_count_map[link_id] = vehicle_count_map.get(link_id, 0) + 1
        # 車両データを整形するのは道路のリンクだけ（交差点の中のコネクタは道路に属さない）
        for link in (link for road in network.roads.getAll() for link in road.links.getAll()):
            assert link.vehicles_df.shape[0] == vehicle_count_map.get(link.get('id'), 0), (step['time'], link.get('id'))

        for queue_counter_id, queue_length in step['queue_lengths']:
            assert network.queue_counters[queue_counter_id].get('current_queue_length') == queue_length

        # 値のない記録（None）は NaN で残る（current_delay は値のある最後の記録を返す）
        for delay_measurement_id, delay in step['delays']:
            value = network.delay_measurements[delay_measurement_id].get('record_list')[-1]['value']
            assert math.isnan(value) if delay is None else value == delay

        for measurement_id, num_vehs in step['detector_counts']:
            assert network.data_collection_measurements[measurement_id].get('current_num_vehs') == num_vehs


def test_update_reads_simulator_four_times_per_step(network):
    port = network.vissim.simulator_port
    port.calls.clear()
    network.update()
    step_reads = [call for call in port.calls if call[0] in STEP_READ_MAP]
    assert len(step_reads) == 4
