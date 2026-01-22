# Copyright (c) Sudeep Dasari, 2023
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import torch.nn.functional as F
from data4robotics.base_residual_agent import BaseResidualAgent


class ResidualPolicyAgent(BaseResidualAgent):
    """Agent for predicting 7-dimensional action vectors using visual observations"""

    def __init__(self, features, action_predictor, shared_mlp, odim,
                 n_cams, use_obs, imgs_per_cam=1, dropout=0,
                 share_cam_features=False, feat_batch_norm=True,
                 pretrained_path=None, restore_shared_mlp=True,
                 base_action_mlp=None):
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

        # Store action predictor head
        self._action_predictor = action_predictor

    def forward(self, imgs, obs, actions, base_policy_actions=None):
        """
        Forward pass for training with MSE loss

        Args:
            imgs: dict of camera images {cam0: (B,C,H,W), ...}
            obs: (B, odim) proprioceptive observations
            actions: (B, ac_chunk, 7) target action vectors - will be squeezed if ac_chunk=1
            base_policy_actions: (B, 7) base policy action vectors (optional)

        Returns:
            loss: scalar MSE loss for action prediction
        """
        s_t = self._encode_with_base_actions(imgs, obs, base_policy_actions)
        pred_actions = self._action_predictor(s_t)

        # Handle action chunk dimension - squeeze if ac_chunk=1
        if actions.dim() == 3 and actions.shape[1] == 1:
            actions = actions.squeeze(1)  # (B, 1, 7) -> (B, 7)

        loss = F.mse_loss(pred_actions, actions)
        return loss

    def get_action(self, imgs, obs, base_policy_actions=None):
        """
        Get predicted action at inference time

        Args:
            imgs: dict of camera images {cam0: (B,C,H,W), ...}
            obs: (B, odim) proprioceptive observations
            base_policy_actions: (B, 7) base policy action vectors (optional)

        Returns:
            actions: (B, 7) predicted action vectors
        """
        s_t = self._encode_with_base_actions(imgs, obs, base_policy_actions)
        return self._action_predictor(s_t)
