# Copyright (c) Sudeep Dasari, 2023
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import torch
from torch import nn
import torch.nn.functional as F


class ActionPredictor(nn.Module):
    """MLP head for predicting 7-dimensional action vectors"""

    def __init__(self, in_dim, hidden_dim=256, num_hidden_layers=2):
        super().__init__()
        layers = []

        # Input layer
        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(nn.ReLU())

        # Hidden layers
        for _ in range(num_hidden_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())

        # Output layer
        layers.append(nn.Linear(hidden_dim, 7))
        layers.append(nn.Tanh())

        self._mlp = nn.Sequential(*layers)

    def forward(self, in_repr):
        """
        Returns predicted 7-dimensional action vectors

        Args:
            in_repr: (B, in_dim) input features

        Returns:
            actions: (B, 7) predicted action vectors
        """
        return self._mlp(in_repr)
