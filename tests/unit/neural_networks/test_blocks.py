"""Q ネットワークの共通の部品（docs/design/refactor-mlp-block.md）のテスト。"""
import pytest
import torch
from torch import nn

from objects.controllers.drl.neural_networks.blocks import MLPNet, buildMLP, hiddenLayerSizes, makeActivation
from tests.fakes.stubs import StubConfig

LEAKY_RELU = {'type': 'leaky_relu', 'leaky_relu': {'alpha': 0.01}}


def _drl_info(num_hidden_layers, rate, compression_type='linear', activation=LEAKY_RELU):
    return {
        'architecture': {
            'proto': {
                'hidden_layers': {'number': {'test': num_hidden_layers}},
                'compression': {'type': compression_type, 'rate': {'test': rate}},
            },
            'common': {'activation_function': activation},
        },
    }


def _layer_types(sequential):
    return [type(layer).__name__ for layer in sequential]


def _linear_shapes(sequential):
    return [(layer.in_features, layer.out_features) for layer in sequential if isinstance(layer, nn.Linear)]


# --- hiddenLayerSizes ---

def test_hidden_layer_sizes_linear():
    # 10 → 50 を 3 等分した点を切り捨てる: 10 + 40/3 = 23.3，10 + 80/3 = 36.7
    assert hiddenLayerSizes(10, 50, 2, 'linear') == [23, 36]


def test_hidden_layer_sizes_geometric():
    # 10 × 5^(1/3) = 17.1，10 × 5^(2/3) = 29.2
    assert hiddenLayerSizes(10, 50, 2, 'geometric') == [17, 29]


def test_hidden_layer_sizes_accepts_float_target():
    # DuelingNet は丸める前の num_inputs * rate に向かって縮める
    assert hiddenLayerSizes(10, 10 * 0.55, 1, 'linear') == [int(10 - (10 - 10 * 0.55) / 2)]


def test_hidden_layer_sizes_without_hidden_layers():
    assert hiddenLayerSizes(10, 50, 0, 'linear') == []
    # 隠れ層がないときは圧縮の型を見ない（今の挙動）
    assert hiddenLayerSizes(10, 50, 0, 'unknown') == []


def test_hidden_layer_sizes_rejects_unknown_type():
    with pytest.raises(NotImplementedError):
        hiddenLayerSizes(10, 50, 1, 'unknown')


# --- makeActivation ---

def test_make_activation_relu():
    assert isinstance(makeActivation({'type': 'relu'}), nn.ReLU)


def test_make_activation_leaky_relu():
    activation = makeActivation(LEAKY_RELU)
    assert isinstance(activation, nn.LeakyReLU)
    assert activation.negative_slope == 0.01


def test_make_activation_rejects_unknown_type():
    with pytest.raises(NotImplementedError):
        makeActivation({'type': 'tanh'})


# --- buildMLP ---

def test_build_mlp_with_hidden_layers_and_final_activation():
    net = buildMLP(4, 8, [6, 7], LEAKY_RELU, final_activation=True)

    assert _layer_types(net) == ['Linear', 'LeakyReLU', 'Linear', 'LeakyReLU', 'Linear', 'LeakyReLU']
    assert _linear_shapes(net) == [(4, 6), (6, 7), (7, 8)]


def test_build_mlp_without_final_activation():
    net = buildMLP(4, 8, [6], {'type': 'relu'}, final_activation=False)

    assert _layer_types(net) == ['Linear', 'ReLU', 'Linear']
    assert _linear_shapes(net) == [(4, 6), (6, 8)]


def test_build_mlp_without_hidden_layers():
    assert _layer_types(buildMLP(4, 8, [], LEAKY_RELU, final_activation=True)) == ['Linear', 'LeakyReLU']
    assert _layer_types(buildMLP(4, 8, [], LEAKY_RELU, final_activation=False)) == ['Linear']


def test_build_mlp_does_not_read_activation_when_not_needed():
    # DuelingNet で隠れ層がないとき，活性化関数の型が未対応でもエラーにならない（今の挙動）
    assert _layer_types(buildMLP(4, 8, [], {'type': 'tanh'}, final_activation=False)) == ['Linear']


# --- MLPNet ---

def _make_mlp_net(num_hidden_layers=2, rate=2.0, final_activation='always', **kwargs):
    return MLPNet(
        StubConfig(drl_info=_drl_info(num_hidden_layers, rate, **kwargs)),
        num_inputs=10,
        layer_key='test',
        gradient_title='test network',
        parameters_title='test network parameters',
        final_activation=final_activation,
    )


def test_mlp_net_sizes_follow_compression_rate():
    net = _make_mlp_net(num_hidden_layers=2, rate=2.0)

    assert net.get('num_inputs') == 10
    assert net.get('num_outputs') == 20
    assert _linear_shapes(net.net) == [(10, 13), (13, 16), (16, 20)]


def test_mlp_net_final_activation_always():
    assert _layer_types(_make_mlp_net(num_hidden_layers=1).net)[-1] == 'LeakyReLU'
    assert _layer_types(_make_mlp_net(num_hidden_layers=0).net) == ['Linear', 'LeakyReLU']


def test_mlp_net_final_activation_only_without_hidden_layers():
    # VehicleEncoderNet の今の挙動: 隠れ層が 0 のときだけ最終層の後に活性化関数を付ける
    with_hidden = _make_mlp_net(num_hidden_layers=1, final_activation='without_hidden_layers')
    without_hidden = _make_mlp_net(num_hidden_layers=0, final_activation='without_hidden_layers')

    assert _layer_types(with_hidden.net) == ['Linear', 'LeakyReLU', 'Linear']
    assert _layer_types(without_hidden.net) == ['Linear', 'LeakyReLU']


def test_mlp_net_rejects_unknown_final_activation():
    with pytest.raises(NotImplementedError):
        _make_mlp_net(final_activation='never')


def test_mlp_net_state_dict_keys():
    # 学習済みモデルを読めるように，パラメータは net.<番号> の下に置く
    net = _make_mlp_net(num_hidden_layers=1)

    assert list(net.state_dict().keys()) == ['net.0.weight', 'net.0.bias', 'net.2.weight', 'net.2.bias']


def test_mlp_net_forward(device):
    net = _make_mlp_net().to(device)

    assert net(torch.randn(3, 10, device=device)).shape == (3, 20)


def test_mlp_net_show_info(capsys):
    net = _make_mlp_net(num_hidden_layers=1)
    net(torch.randn(2, 10)).sum().backward()

    net.showInfo('parameters')
    net.showInfo('gradient')
    lines = capsys.readouterr().out.splitlines()

    num_params = sum(param.numel() for param in net.parameters())
    assert lines[0] == f"test network parameters: {num_params}"
    assert lines[1] == 'test network:'
    assert lines[2].startswith('linear layer 1: weight = ')
    assert lines[3].startswith('linear layer 2: weight = ')
    assert len(lines) == 4


def test_mlp_net_show_info_rejects_unknown_type():
    with pytest.raises(NotImplementedError):
        _make_mlp_net().showInfo('unknown')
