# Copyright (c) Sudeep Dasari, 2023
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import torch
from torch import nn
from data4robotics.trainers.base import BaseTrainer


class ResidualPolicyTrainer(BaseTrainer):
    def training_step(self, batch, global_step):
        """
        Training step for action prediction using MSE loss

        Args:
            batch: ((imgs, obs), actions, base_policy_actions) where actions are (B, ac_chunk, 7) action vectors
            global_step: current training iteration

        Returns:
            loss: MSE loss for action prediction
        """
        (imgs, obs), actions, base_policy_actions = batch
        imgs = {k: v.to(self.device_id) for k, v in imgs.items()}
        obs = obs.to(self.device_id)
        actions = actions.to(self.device_id)
        base_policy_actions = base_policy_actions.to(self.device_id)

        loss = self.model(imgs, obs, actions, base_policy_actions=base_policy_actions)
        self.log("action_loss", global_step, loss.item())
        if self.is_train:
            self.log("lr", global_step, self.lr)
        return loss

    def eval_step(self, batch):
        """
        Evaluation step for computing predictions and metrics

        Args:
            batch: ((imgs, obs), actions, base_policy_actions) where actions are (B, ac_chunk, 7) action vectors

        Returns:
            predictions: (B, ac_chunk, 7) predicted action vectors
            labels: (B, ac_chunk, 7) ground truth action vectors
            loss: scalar MSE loss
        """
        (imgs, obs), actions, base_policy_actions = batch
        imgs = {k: v.to(self.device_id) for k, v in imgs.items()}
        obs = obs.to(self.device_id)
        actions = actions.to(self.device_id)
        base_policy_actions = base_policy_actions.to(self.device_id)

        with torch.no_grad():
            loss = self.model(imgs, obs, actions, base_policy_actions=base_policy_actions)
            predictions = self.model.get_action(imgs, obs, base_policy_actions=base_policy_actions)

        return predictions, actions, loss

    @staticmethod
    def compute_metrics(predictions, labels):
        """
        Compute regression metrics for action prediction

        Args:
            predictions: (N, 7) or (N, ac_chunk, 7) predicted action vectors
            labels: (N, 7) or (N, ac_chunk, 7) ground truth action vectors

        Returns:
            dict with MSE, MAE, and per-dimension MAE
        """
        # Convert to numpy for easier computation
        preds = predictions.cpu().numpy() if torch.is_tensor(predictions) else predictions
        labs = labels.cpu().numpy() if torch.is_tensor(labels) else labels

        # Squeeze if we have action chunk dimension of 1
        if len(preds.shape) == 3 and preds.shape[1] == 1:
            preds = preds.squeeze(1)
        if len(labs.shape) == 3 and labs.shape[1] == 1:
            labs = labs.squeeze(1)

        # Compute MSE and MAE
        mse = ((preds - labs) ** 2).mean()
        mae = abs(preds - labs).mean()

        # Compute per-dimension MAE
        per_dim_mae = abs(preds - labs).mean(axis=0)

        metrics = {
            'mse': float(mse),
            'mae': float(mae),
        }

        # Add per-dimension metrics
        for i in range(7):
            metrics[f'mae_dim{i}'] = float(per_dim_mae[i])

        return metrics
