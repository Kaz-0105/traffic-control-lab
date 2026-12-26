import pytest


@pytest.fixture(autouse=True)
def require_sumo():
    pytest.importorskip('sumo', reason='SUMO がない（uv sync --group sumo）')
    pytest.importorskip('traci', reason='TraCI がない（uv sync --group sumo）')
