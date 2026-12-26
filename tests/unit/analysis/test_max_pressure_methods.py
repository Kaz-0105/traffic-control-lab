"""methods.yaml の Max-Pressure の標準と改良版が，設定（config_*/config.yaml）で分かれることのテスト。"""
import pandas as pd

from analysis.methods import loadMethods, selectMethods


def test_standard_and_movable_are_separate_methods():
    catalog = pd.DataFrame({
        'control_method': ['max_pressure', 'max_pressure', 'scoot'],
        'simulator_id': [1, 1, 1], 'config_id': [1, 2, 1], 'intersection': [1, 1, 1],
        'layout': ['9-4-1/all_3'] * 3, 'inflow': ['balanced_800'] * 3,
        'cfg.pressure_type': [None, 'movable', None],
    })
    methods = loadMethods()

    selected, _ = selectMethods(catalog, [methods['max_pressure'], methods['max_pressure_movable']])

    assert dict(zip(selected['method'].astype(str), selected['config_id'])) == {'max_pressure': 1, 'max_pressure_movable': 2}
