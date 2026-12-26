"""バックエンドの選択（objects/simulator/backends）と simulation.backend の設定のテスト。"""
import subprocess
import sys

import pytest

from config.config import DEFAULT_SUMO_SETTINGS, dataDirPath, normalizeBackendSettings
from libs.errors import SimulatorError
from objects.simulator.backends import VISSIM_CONNECT_RETRIES, createVissimPort


def test_backend_defaults_to_vissim():
    assert normalizeBackendSettings({}) == ('vissim', DEFAULT_SUMO_SETTINGS)


def test_sumo_settings_override_defaults():
    backend, sumo = normalizeBackendSettings({'backend': 'sumo', 'sumo': {'gui': True}})
    assert backend == 'sumo'
    assert sumo == {**DEFAULT_SUMO_SETTINGS, 'gui': True}


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match='cityflow'):
        normalizeBackendSettings({'backend': 'cityflow'})


def test_data_dir_is_unchanged_for_vissim(tmp_path):
    assert dataDirPath(tmp_path, 'vissim') == tmp_path / 'data'
    assert dataDirPath(tmp_path, 'sumo') == tmp_path / 'data' / 'sumo'


class FakeVissimCom:
    def __init__(self):
        self.loaded = []
        self.Graphics = self

    def LoadNet(self, path):
        self.loaded.append(path)

    def LoadLayout(self, path):
        self.loaded.append(path)

    def SetAttValue(self, name, value):
        self.loaded.append((name, value))


def test_vissim_port_retries_connection_then_loads():
    com = FakeVissimCom()
    attempts = []

    def dispatch(prog_id):
        attempts.append(prog_id)
        if len(attempts) < VISSIM_CONNECT_RETRIES:
            raise OSError('busy')
        return com

    createVissimPort({'inpx': 'a.inpx', 'layx': 'a.layx'}, dispatch=dispatch, sleep=lambda _: None)

    assert len(attempts) == VISSIM_CONNECT_RETRIES
    assert com.loaded == ['a.inpx', 'a.layx', ('QuickMode', True)]


def test_vissim_port_gives_up_after_retries():
    def dispatch(prog_id):
        raise OSError('no vissim')

    with pytest.raises(SimulatorError, match='VIS-'):
        createVissimPort({'inpx': 'a', 'layx': 'b'}, dispatch=dispatch, sleep=lambda _: None)


def test_import_vissim_without_win32com():
    # win32com を import できない環境でも objects.simulator.vissim を読み込める
    code = (
        "import sys, builtins\n"
        "real_import = builtins.__import__\n"
        "def guarded(name, *args, **kwargs):\n"
        "    if name.startswith('win32com') or name.startswith('pythoncom'):\n"
        "        raise ImportError(name)\n"
        "    return real_import(name, *args, **kwargs)\n"
        "builtins.__import__ = guarded\n"
        "import objects.simulator.vissim\n"
    )
    subprocess.run([sys.executable, '-c', code], check=True)
