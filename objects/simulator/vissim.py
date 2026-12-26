from libs.common import Common
from libs.layout import getVissimFilePathMap
from config.config import Config
from libs.executor import Executor
from libs.errors import ErrorCode, SimulatorError, coded_call
from libs.shared_resource import SharedResources
from objects.network.network import Network
from objects.simulator.simulation import Simulation
from objects.simulator.backends import createSimulatorPort

import torch

class Vissim(Common):
    def __init__(self, root_dir_path):
        super().__init__()

        # set root_dir_path
        self.root_dir_path = root_dir_path

        # initialize config, executor, and shared_resources
        self.config = Config(self)
        self.executor = Executor(self)
        self.shared_resources = SharedResources(self)

        # init properties
        self._initProps()

        # init simulation and network
        self.simulation = Simulation(self)
        self.network = Network(self)

        # set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        return

    def _initProps(self):
        # set layout file path map
        simulator_info = self.config.get('simulator_info')
        self.layout_dir_path = self.config.get('layout_dir_path')
        self.layout_file_path_map = getVissimFilePathMap(self.layout_dir_path)

        # set control method
        self.control_method = simulator_info['control_method']

        # set simulation count
        self.simulation_id = 1
        return

    def _open(self):
        # simulation.backend に応じたポートを作る（Vissim なら COM に接続して道路網を読み込む）
        self.simulator_port = createSimulatorPort(self)

    def _activate(self):
        config_updated = self.config.get('update_flg')
        if config_updated:
            coded_call(ErrorCode.CONFIG_PARSE, 'Runtime configuration update failed', self.config.update)

        coded_call(ErrorCode.SIMULATION_SETUP, 'Simulation parameter initialization failed', self.simulation.activate, self.simulation_id)
        coded_call(
            ErrorCode.VISSIM_ACTIVATE, 'Network initialization failed', self.network.activate,
            reuse_topology=self.simulation_id > 1 and not config_updated,
        )
        return

    def _showInfo(self, type, value=None):
        if type == 'com':
            print(f'status: fail to connect to vissim com interface. retrying... (attempt {value})')
        else:
            raise NotImplementedError(f"Not supported info type: {type}")
        return
    
    def run(self):
        try:
            coded_call(ErrorCode.VISSIM_ACTIVATE, 'Vissim startup failed', self._open)
            while True:
                coded_call(ErrorCode.SIMULATION_SETUP, 'Vissim/network activation failed', self._activate)
                self.simulation.run()
                if self.simulation.get('finish_flg'):
                    break
                # run() は結果と学習状態の保存まで行う。終了判定の後でだけ次の回を準備する。
                self.simulator_port.stop()
                self.simulation_id += 1
        except BaseException as error:
            self._cleanup(error)
            raise
        else:
            self._cleanup()
        return

    def _cleanup(self, original_error=None):
        cleanup_steps = []
        if hasattr(self, 'simulator_port'):
            cleanup_steps.append((ErrorCode.VISSIM_CONFIGURE, 'Vissim shutdown failed', self.simulator_port.shutdown))
        cleanup_steps.extend([
            (ErrorCode.OBSERVER_STOP, 'Config observer shutdown failed', self.config.stopObserver),
            (ErrorCode.ASYNC_WAIT, 'Background worker shutdown failed', self.executor.shutdown),
        ])
        first_error = None
        for code, message, operation in cleanup_steps:
            try:
                coded_call(code, message, operation)
            except Exception as error:
                if original_error is not None:
                    original_error.add_note(str(error))
                elif first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error
