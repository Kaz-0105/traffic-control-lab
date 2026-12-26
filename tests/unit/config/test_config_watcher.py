"""設定ファイルの監視（`Config` の `Observer` と `ConfigFileEventHandler`）のテスト。"""
import pytest
from watchdog.events import FileModifiedEvent

from config import config as config_module
from config.config import Config, ConfigFileEventHandler
from libs.common import Common


def make_config(root_dir_path, config_change_flg):
    config = Config.__new__(Config)
    Common.__init__(config)
    config.root_dir_path = root_dir_path
    config.config_change_flg = config_change_flg
    config.update_flg = False
    return config


@pytest.mark.parametrize('relative_path, expected', [
    ('config/config.yaml', True),
    ('config/figure_config.yaml', False),
    ('config/meta/phases/phases_4.csv', False),
    ('layout/7-4-1/epsilons.csv', False),
])
def test_only_config_yaml_requests_reload(tmp_path, relative_path, expected):
    config = make_config(tmp_path, config_change_flg=True)
    handler = ConfigFileEventHandler(config)

    handler.on_modified(FileModifiedEvent(str(tmp_path / relative_path)))

    assert config.get('update_flg') is expected


class FakeObserver:
    instances = []

    def __init__(self):
        self.scheduled = []
        self.log = []
        FakeObserver.instances.append(self)

    def schedule(self, handler, path, recursive):
        self.scheduled.append((handler, path, recursive))

    def start(self):
        self.log.append('start')

    def stop(self):
        self.log.append('stop')

    def join(self):
        self.log.append('join')


@pytest.fixture
def fake_observer(monkeypatch):
    FakeObserver.instances = []
    monkeypatch.setattr(config_module, 'Observer', FakeObserver)
    return FakeObserver


def test_watcher_watches_config_dir_only(tmp_path, fake_observer):
    config = make_config(tmp_path, config_change_flg=True)

    config._startWatcher()
    config.stopObserver()

    [observer] = fake_observer.instances
    [(handler, path, recursive)] = observer.scheduled
    assert isinstance(handler, ConfigFileEventHandler)
    assert path == tmp_path / 'config'
    assert recursive is False
    assert observer.log == ['start', 'stop', 'join']


def test_no_watcher_when_reload_disabled(tmp_path, fake_observer):
    config = make_config(tmp_path, config_change_flg=False)

    config._startWatcher()
    config.stopObserver()

    assert fake_observer.instances == []
