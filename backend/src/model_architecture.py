import torch
import torch.nn as nn
from torch.utils.data import Dataset


class PM25Dataset(Dataset):
    def __init__(self, features, targets):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.targets[index]


class EnhancedDeepModel(nn.Module):
    def __init__(self, input_dim, hidden_layers, dropout_rate, activation="relu"):
        super().__init__()
        self.hidden_layers = hidden_layers

        layers = []
        in_features = input_dim
        for out_features in hidden_layers:
            layers.extend([
                nn.Linear(in_features, out_features),
                nn.BatchNorm1d(out_features),
                self._get_activation(activation),
                nn.Dropout(dropout_rate),
            ])
            in_features = out_features

        self.res_layers = nn.ModuleList()
        for index in range(2, len(hidden_layers)):
            in_dim = hidden_layers[index - 2]
            out_dim = hidden_layers[index]
            if in_dim == out_dim:
                self.res_layers.append(nn.Identity())
            else:
                self.res_layers.append(nn.Sequential(
                    nn.Linear(in_dim, out_dim),
                    nn.BatchNorm1d(out_dim),
                ))

        self.layers = nn.ModuleList(layers)
        self.output_layer = nn.Linear(in_features, 1)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @staticmethod
    def _get_activation(name):
        return {
            "relu": nn.ReLU,
            "elu": nn.ELU,
            "selu": nn.SELU,
        }.get(name, nn.ReLU)()

    def forward(self, inputs):
        module_outputs = []
        current_output = inputs
        module_index = 0

        for layer_index, layer in enumerate(self.layers):
            current_output = layer(current_output)
            if (layer_index + 1) % 4 != 0:
                continue

            module_outputs.append(current_output)
            module_index += 1
            if module_index < 3:
                continue

            residual = self.res_layers[module_index - 3](module_outputs[module_index - 3])
            if residual.shape != current_output.shape:
                raise ValueError(
                    f"Residual shape {residual.shape} does not match output shape {current_output.shape}"
                )
            current_output = current_output + residual
            module_outputs[-1] = current_output

        return self.output_layer(current_output)
