"""Neural encoder with dual batch normalization and magnitude weight pruning."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


class PruneLinear(nn.Linear):
    """Linear layer supporting binary weight masking for the pruned pathway."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features, bias=bias)
        self.register_buffer("prune_mask", torch.ones_like(self.weight))
        self.prune_flag = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight * self.prune_mask if self.prune_flag else self.weight
        return F.linear(x, weight, self.bias)

    def set_prune_flag(self, flag: bool) -> None:
        self.prune_flag = bool(flag)


class DualBatchNorm1d(nn.Module):
    """Pathway-specific BatchNorm1d maintaining separate statistics for full and pruned passes."""

    def __init__(self, num_features: int, bn_names=("nonprune", "prune")):
        super().__init__()
        self.bn_names = tuple(bn_names)
        self.bns = nn.ModuleList([nn.BatchNorm1d(num_features) for _ in self.bn_names])
        self.bn_idx = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bns[self.bn_idx](x)

    def set_bn_name(self, name: str) -> None:
        self.bn_idx = self.bn_names.index(name)


def _weights_init(module: nn.Module) -> None:
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        init.kaiming_normal_(module.weight)


class ScEncoder(nn.Module):
    """Three-layer MLP encoder (input_dim -> 256 -> 64 -> 128) with pruning and dual BN."""

    def __init__(
        self,
        input_dim: int = 2000,
        encode_layers=(256, 64),
        z_dim: int = 128,
        bn_names=("nonprune", "prune"),
    ):
        super().__init__()
        self.bn_names = tuple(bn_names)
        self.prune_flag = False

        self.fc1 = PruneLinear(input_dim, encode_layers[0], bias=True)
        self.bn1 = DualBatchNorm1d(encode_layers[0], bn_names=self.bn_names)

        self.fc2 = PruneLinear(encode_layers[0], encode_layers[1], bias=False)
        self.bn2 = DualBatchNorm1d(encode_layers[1], bn_names=self.bn_names)

        self.fc3 = PruneLinear(encode_layers[1], z_dim, bias=False)
        self.bn3 = DualBatchNorm1d(z_dim, bn_names=self.bn_names)

        self.relu = nn.ReLU(inplace=True)
        self.apply(_weights_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bn_name = "prune" if self.prune_flag else "nonprune"
        self.bn1.set_bn_name(bn_name)
        self.bn2.set_bn_name(bn_name)
        self.bn3.set_bn_name(bn_name)

        x = self.relu(self.bn1(self.fc1(x)))
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.bn3(self.fc3(x))
        return x

    def set_prune_flag(self, flag: bool) -> None:
        self.prune_flag = bool(flag)
        for module in self.modules():
            if isinstance(module, PruneLinear):
                module.set_prune_flag(flag)


class WeightPruner:
    """Global magnitude pruning over all PruneLinear layers."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.layers = [m for m in model.modules() if isinstance(m, PruneLinear)]

    def apply_magnitude_pruning(self, prune_percent: float = 0.75) -> None:
        if prune_percent <= 0:
            for layer in self.layers:
                layer.prune_mask.fill_(1.0)
            return

        all_weights = np.concatenate(
            [layer.weight.detach().abs().cpu().numpy().ravel() for layer in self.layers]
        )
        threshold = float(np.percentile(all_weights, prune_percent * 100.0))
        for layer in self.layers:
            mask = (layer.weight.detach().abs() >= threshold).to(layer.weight.dtype)
            layer.prune_mask.copy_(mask)
