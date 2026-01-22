# Copyright (c) Sudeep Dasari, 2023
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import torch
from torch import nn
import torch.nn.functional as F


class BinaryClassifier(nn.Module):
    """Binary classification head for predicting success/failure labels"""

    def __init__(self, in_dim):
        super().__init__()
        self._classifier = nn.Linear(in_dim, 1)

    def forward(self, in_repr):
        """
        Returns logits for binary classification

        Args:
            in_repr: (B, in_dim) input features

        Returns:
            logits: (B,) binary classification logits
        """
        return self._classifier(in_repr).squeeze(-1)

    def get_prediction(self, in_repr):
        """
        Returns binary predictions (0 or 1)

        Args:
            in_repr: (B, in_dim) input features

        Returns:
            predictions: (B,) binary predictions {0, 1}
        """
        logits = self(in_repr)
        return (torch.sigmoid(logits) > 0.5).long()

    def get_probabilities(self, in_repr):
        """
        Returns probabilities for positive class

        Args:
            in_repr: (B, in_dim) input features

        Returns:
            probs: (B,) probabilities for positive class
        """
        logits = self(in_repr)
        return torch.sigmoid(logits)
