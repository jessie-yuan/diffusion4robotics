# Copyright (c) Sudeep Dasari, 2023
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import torch
import torch.nn.functional as F
from data4robotics.base_residual_agent import BaseResidualAgent


class ClassifierAgent(BaseResidualAgent):
    """Agent for binary classification tasks using visual observations"""

    def __init__(self, features, classifier, shared_mlp, odim,
                 n_cams, use_obs, imgs_per_cam=1, dropout=0,
                 share_cam_features=False, feat_batch_norm=True,
                 pos_weight=None, pretrained_path=None,
                 restore_shared_mlp=True, base_action_mlp=None):
        super().__init__(
            features=features,
            shared_mlp=shared_mlp,
            odim=odim,
            n_cams=n_cams,
            use_obs=use_obs,
            imgs_per_cam=imgs_per_cam,
            dropout=dropout,
            share_cam_features=share_cam_features,
            feat_batch_norm=feat_batch_norm,
            pretrained_path=pretrained_path,
            restore_shared_mlp=restore_shared_mlp,
            base_action_mlp=base_action_mlp,
        )

        # Store classifier head
        self._classifier = classifier

        # Store class weighting for imbalanced datasets
        if pos_weight is not None:
            self.register_buffer('pos_weight', torch.tensor(pos_weight, dtype=torch.float32))
        else:
            self.pos_weight = None

    def forward(self, imgs, obs, labels, base_policy_actions=None):
        """
        Forward pass for training with binary cross-entropy loss

        Args:
            imgs: dict of camera images {cam0: (B,C,H,W), ...}
            obs: (B, odim) proprioceptive observations
            labels: (B,) binary labels {0, 1}
            base_policy_actions: (B, 7) base policy action vectors (optional)

        Returns:
            loss: scalar binary cross-entropy loss (weighted if pos_weight is set)
        """
        s_t = self._encode_with_base_actions(imgs, obs, base_policy_actions)
        logits = self._classifier(s_t)
        loss = F.binary_cross_entropy_with_logits(logits, labels.float(),
                                                   pos_weight=self.pos_weight)
        return loss

    def get_prediction(self, imgs, obs, base_policy_actions=None):
        """
        Get binary predictions at inference time

        Args:
            imgs: dict of camera images {cam0: (B,C,H,W), ...}
            obs: (B, odim) proprioceptive observations
            base_policy_actions: (B, 7) base policy action vectors (optional)

        Returns:
            predictions: (B,) binary predictions {0, 1}
        """
        s_t = self._encode_with_base_actions(imgs, obs, base_policy_actions)
        return self._classifier.get_prediction(s_t)

    def get_probabilities(self, imgs, obs, base_policy_actions=None):
        """
        Get probabilities for positive class

        Args:
            imgs: dict of camera images {cam0: (B,C,H,W), ...}
            obs: (B, odim) proprioceptive observations
            base_policy_actions: (B, 7) base policy action vectors (optional)

        Returns:
            probs: (B,) probabilities for positive class
        """
        s_t = self._encode_with_base_actions(imgs, obs, base_policy_actions)
        return self._classifier.get_probabilities(s_t)
