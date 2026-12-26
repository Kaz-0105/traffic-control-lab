"""Q ネットワークの共通の部品（docs/design/refactor-mlp-block.md）。

MLP（全結合層と活性化関数を交互に積んだネットワーク）を設定から組み立てる。
層の並びは書き換え前の各サブネットワークと同じにしてあり，state_dict のキー
（`net.<番号>.weight` など）と，乱数を固定したときの初期値が変わらない。
"""
from torch import nn

from libs.torch_module import ExtendedModule


def hiddenLayerSizes(num_inputs, target, num_hidden_layers, compression_type):
    """num_inputs から target に向かって幅を変える隠れ層の幅のリスト（切り捨て）。

    - linear: 等差に変える
    - geometric: 等比に変える
    """
    sizes = []
    for layer_id in range(1, num_hidden_layers + 1):
        if compression_type == 'linear':
            sizes.append(int(num_inputs - (layer_id * (num_inputs - target) / (num_hidden_layers + 1))))
        elif compression_type == 'geometric':
            sizes.append(int(num_inputs * (target / num_inputs) ** (layer_id / (num_hidden_layers + 1))))
        else:
            raise NotImplementedError(f"Not supported compression type: {compression_type}")
    return sizes


def makeActivation(activation_info):
    """設定の activation_function（`drl.architecture.common.activation_function`）から活性化関数を作る。"""
    activation_function = activation_info['type']
    if activation_function == 'leaky_relu':
        return nn.LeakyReLU(activation_info['leaky_relu']['alpha'])
    if activation_function == 'relu':
        return nn.ReLU()
    raise NotImplementedError(f"Not supported activation function: {activation_function}")


def buildMLP(num_inputs, num_outputs, hidden_sizes, activation_info, final_activation):
    """Linear → 活性化関数 を隠れ層の数だけ並べ，最後に出力の Linear を置く。

    final_activation が True なら，出力の Linear の後にも活性化関数を付ける。
    """
    layers = []
    in_features = num_inputs
    for out_features in hidden_sizes:
        layers.append(nn.Linear(in_features, out_features))
        layers.append(makeActivation(activation_info))
        in_features = out_features

    layers.append(nn.Linear(in_features, num_outputs))
    if final_activation:
        layers.append(makeActivation(activation_info))

    return nn.Sequential(*layers)


def printGradientNorms(title, sequential):
    """Linear 層ごとの重みとバイアスの勾配のノルムを表示する。"""
    print(f"{title}:")

    counter = 1
    for layer in sequential:
        if not isinstance(layer, nn.Linear):
            continue

        print(f"linear layer {counter}: weight = {layer.weight.grad.norm().item():.3f}, bias = {layer.bias.grad.norm().item():.3f}")
        counter += 1
    return


class MLPNet(ExtendedModule):
    """設定の `drl.architecture.proto` の layer_key の値で組み立てる MLP。

    - 出力の数は int(num_inputs * 圧縮率)
    - final_activation:
        - 'always': 出力の Linear の後に活性化関数を付ける
        - 'without_hidden_layers': 隠れ層が 0 のときだけ付ける（VehicleEncoderNet の今の挙動）
    """

    FINAL_ACTIVATIONS = ('always', 'without_hidden_layers')

    def __init__(self, config, num_inputs, layer_key, gradient_title, parameters_title, final_activation='always'):
        super().__init__()

        if final_activation not in self.FINAL_ACTIVATIONS:
            raise NotImplementedError(f"Not supported final activation: {final_activation}")

        self.config = config
        self.gradient_title = gradient_title
        self.parameters_title = parameters_title

        architecture = self.config.get('drl_info')['architecture']
        self.activation_info = architecture['common']['activation_function']
        self.num_hidden_layers = architecture['proto']['hidden_layers']['number'][layer_key]
        self.compression_type = architecture['proto']['compression']['type']
        self.compression_rate = architecture['proto']['compression']['rate'][layer_key]

        self.num_inputs = num_inputs
        self.num_outputs = int(num_inputs * self.compression_rate)
        self.hidden_sizes = hiddenLayerSizes(self.num_inputs, self.num_outputs, self.num_hidden_layers, self.compression_type)

        if final_activation == 'always':
            use_final_activation = True
        else:
            use_final_activation = self.num_hidden_layers == 0

        self.net = buildMLP(self.num_inputs, self.num_outputs, self.hidden_sizes, self.activation_info, use_final_activation)
        return

    def forward(self, x):
        return self.net(x)

    def showInfo(self, type):
        if type == 'gradient':
            printGradientNorms(self.gradient_title, self.net)

        elif type == 'parameters':
            num_params = sum(p.numel() for p in self.parameters())
            print(f"{self.parameters_title}: {num_params}")

        else:
            raise NotImplementedError(f"Not supported type: {type}")

        return
