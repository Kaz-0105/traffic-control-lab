"""シミュレーターのバックエンド（simulation.backend）からポートを作る。

Vissim の COM（win32com）と SUMO（traci / libsumo）は，選んだバックエンドの分岐の中でだけ import する。
"""
import time

from libs.errors import ErrorCode, coded_call

VISSIM_PROG_ID = 'Vissim.Vissim'
VISSIM_CONNECT_RETRIES = 3
VISSIM_CONNECT_WAIT_SECONDS = 60


def createSimulatorPort(vissim):
    """`Vissim`（起動役）の設定から，道路網を読み込んだ状態のポートを返す。"""
    simulator_info = vissim.config.get('simulator_info')
    backend = simulator_info.get('backend', 'vissim')
    if backend == 'vissim':
        return createVissimPort(vissim.layout_file_path_map)
    if backend == 'sumo':
        from objects.simulator.backends.sumo.adapter import createSumoPort
        return createSumoPort(vissim)
    raise NotImplementedError(f'Not supported simulation backend: {backend}')


def createVissimPort(layout_file_path_map, dispatch=None, sleep=time.sleep):
    from objects.simulator.simulator_port import VissimComAdapter

    if dispatch is None:
        import win32com.client
        dispatch = win32com.client.Dispatch

    for attempt in range(1, VISSIM_CONNECT_RETRIES + 1):
        try:
            com = coded_call(
                ErrorCode.VISSIM_CONNECT,
                f'Vissim COM connection failed (attempt {attempt}/{VISSIM_CONNECT_RETRIES})',
                dispatch, VISSIM_PROG_ID,
            )
            break
        except Exception:
            if attempt == VISSIM_CONNECT_RETRIES:
                raise
            sleep(VISSIM_CONNECT_WAIT_SECONDS)

    port = VissimComAdapter(com)
    coded_call(
        ErrorCode.VISSIM_ACTIVATE, 'Vissim port initialization failed',
        port.load, layout_file_path_map['inpx'], layout_file_path_map['layx'],
    )
    port.enable_quick_mode()
    return port
