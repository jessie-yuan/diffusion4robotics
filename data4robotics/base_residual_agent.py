# Copyright (c) Sudeep Dasari, 2023
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import torch, copy
from torch import nn


class BaseResidualAgent(nn.Module):
    """
    Base class for residual agents that share:
    - Visual feature extraction
    - Shared MLP for encoding observations
    - Optional base action MLP for conditioning on base policy actions
    - Pretrained weight restoration
    """

    def __init__(self, features, shared_mlp, odim, n_cams, use_obs,
                 imgs_per_cam=1, dropout=0, share_cam_features=False,
                 feat_batch_norm=True, pretrained_path=None,
                 restore_shared_mlp=True, base_action_mlp=None):
        super().__init__()

        # Store visual features (duplicate weights if shared)
        self._share_cam_features = share_cam_features
        self.embed_dim = features.embed_dim * n_cams * imgs_per_cam
        if self._share_cam_features:
            self.visual_features = features
        else:
            feat_list = [features] + [copy.deepcopy(features)
                                      for _ in range(1, n_cams)]
            self.visual_features = nn.ModuleList(feat_list)

        # Build shared MLP layers
        self._odim = odim if use_obs else 0
        self._use_obs, self._n_cams = bool(use_obs), n_cams
        mlp_in = self._odim + self.embed_dim
        mlp_def = [mlp_in] + shared_mlp
        layers = [nn.BatchNorm1d(num_features=mlp_in)] if feat_batch_norm \
                 else []
        for i, o in zip(mlp_def[:-1], mlp_def[1:]):
            layers.append(nn.Dropout(dropout))
            layers.append(nn.Linear(i, o))
            layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        self._shared_mlp = nn.Sequential(*layers)
        self.obs_enc_dim = mlp_def[-1]

        # Build base action MLP if specified
        self._use_base_actions = base_action_mlp is not None
        if self._use_base_actions:
            base_action_mlp_def = [7] + base_action_mlp
            base_action_layers = []
            for i, o in zip(base_action_mlp_def[:-1], base_action_mlp_def[1:]):
                base_action_layers.append(nn.Dropout(dropout))
                base_action_layers.append(nn.Linear(i, o))
                base_action_layers.append(nn.ReLU())
            base_action_layers.append(nn.Dropout(dropout))
            self._base_action_mlp = nn.Sequential(*base_action_layers)

        # Restore pretrained weights if provided
        if pretrained_path is not None:
            self.restore_from_pretrained(pretrained_path, restore_shared_mlp=restore_shared_mlp)

    def _shared_forward(self, imgs, obs):
        """Encode images and observations through shared MLP."""
        shared_in = torch.cat((self.embed(imgs), obs), dim=1) if self._use_obs \
                    else self.embed(imgs)
        return self._shared_mlp(shared_in)

    def _encode_with_base_actions(self, imgs, obs, base_policy_actions=None):
        """
        Encode observations and optionally concatenate with base action features.

        Args:
            imgs: dict of camera images {cam0: (B,C,H,W), ...}
            obs: (B, odim) proprioceptive observations
            base_policy_actions: (B, 7) base policy action vectors (optional)

        Returns:
            s_t: (B, feature_dim) encoded features
        """
        s_t = self._shared_forward(imgs, obs)

        if self._use_base_actions and base_policy_actions is not None:
            base_action_features = self._base_action_mlp(base_policy_actions)
            s_t = torch.cat([s_t, base_action_features], dim=1)

        return s_t

    def embed(self, imgs):
        """Embed camera images through visual feature extractors."""
        def embed_helper(net, im):
            if len(im.shape) == 5:
                B, T, C, H, W = im.shape
                embeds = net(im.reshape((B * T, C, H, W)))
                embeds = embeds.reshape((B, T * net.embed_dim))
                return embeds
            return net(im)

        if self._share_cam_features:
            embeds = [embed_helper(self.visual_features, imgs[f'cam{i}'])
                      for i in range(self._n_cams)]
        else:
            embeds = [embed_helper(net, imgs[f'cam{i}'])
                      for i, net in enumerate(self.visual_features)]
        return torch.cat(embeds, dim=1)

    @property
    def odim(self):
        return self._odim

    @property
    def n_cams(self):
        return self._n_cams

    def restore_features(self, restore_path):
        """
        Legacy method for restoring only visual features.
        Use restore_from_pretrained() for more control.
        """
        if not restore_path:
            print('No restore path supplied!')
            return
        state_dict = torch.load(restore_path, map_location='cpu')['features']
        self.visual_features.load_state_dict(state_dict)
        print(f"Restored visual features from {restore_path}!")

    def restore_from_pretrained(self, pretrained_path, restore_shared_mlp=True):
        """
        Restore weights from a pretrained checkpoint.

        Args:
            pretrained_path: Path to pretrained checkpoint (.ckpt file)
            restore_shared_mlp: If True, restore shared MLP weights in addition to visual features

        This method loads the visual encoder and optionally the shared MLP from a pretrained
        model. The task-specific head is randomly initialized and will be trained from scratch.
        """
        if not pretrained_path:
            print('No pretrained path supplied!')
            return

        print(f"\nLoading pretrained weights from: {pretrained_path}")
        checkpoint = torch.load(pretrained_path, map_location='cpu')

        # Extract the model state dict
        if 'model' in checkpoint:
            pretrained_state = checkpoint['model']
        else:
            pretrained_state = checkpoint

        # Restore visual features
        visual_keys = [k for k in pretrained_state.keys() if k.startswith('visual_features.')]
        if visual_keys:
            visual_state = {k.replace('visual_features.', ''): v for k, v in pretrained_state.items()
                           if k.startswith('visual_features.')}
            self.visual_features.load_state_dict(visual_state)
            print(f"  Restored visual features ({len(visual_keys)} parameters)")
        else:
            print("  No visual features found in checkpoint")

        # Optionally restore shared MLP
        if restore_shared_mlp:
            mlp_keys = [k for k in pretrained_state.keys() if k.startswith('_shared_mlp.')]
            if mlp_keys:
                mlp_state = {k.replace('_shared_mlp.', ''): v for k, v in pretrained_state.items()
                            if k.startswith('_shared_mlp.')}

                # Check if architectures match
                try:
                    self._shared_mlp.load_state_dict(mlp_state, strict=True)
                    print(f"  Restored shared MLP ({len(mlp_keys)} parameters)")
                except RuntimeError as e:
                    print(f"  Shared MLP architecture mismatch - skipping MLP restoration")
                    print(f"    Error: {str(e)[:100]}...")
            else:
                print("  No shared MLP found in checkpoint")
        else:
            print("  Skipping shared MLP restoration (restore_shared_mlp=False)")

        print(f"Pretrained weight loading complete!\n")
