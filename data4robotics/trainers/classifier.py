# Copyright (c) Sudeep Dasari, 2023
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import torch
from torch import nn
from data4robotics.trainers.base import BaseTrainer


class ClassifierTrainer(BaseTrainer):
    def training_step(self, batch, global_step):
        """
        Training step for binary classification

        Args:
            batch: ((imgs, obs), labels) where labels are binary {0, 1}
            global_step: current training iteration

        Returns:
            loss: binary cross-entropy loss
        """
        (imgs, obs), labels, base_policy_actions = batch
        imgs = {k: v.to(self.device_id) for k, v in imgs.items()}
        obs = obs.to(self.device_id)
        labels = labels.to(self.device_id)
        base_policy_actions = base_policy_actions.to(self.device_id)

        loss = self.model(imgs, obs, labels, base_policy_actions)
        self.log("classifier_loss", global_step, loss.item())
        if self.is_train:
            self.log("lr", global_step, self.lr)
        return loss

    def eval_step(self, batch):
        """
        Evaluation step for computing predictions and metrics

        Args:
            batch: ((imgs, obs), labels, base_policy_actions) where labels are binary {0, 1}

        Returns:
            predictions: (B,) binary predictions {0, 1}
            labels: (B,) ground truth labels
            loss: scalar binary cross-entropy loss
        """
        (imgs, obs), labels, base_policy_actions = batch
        imgs = {k: v.to(self.device_id) for k, v in imgs.items()}
        obs = obs.to(self.device_id)
        labels = labels.to(self.device_id)
        base_policy_actions = base_policy_actions.to(self.device_id)

        with torch.no_grad():
            loss = self.model(imgs, obs, labels, base_policy_actions)
            predictions = self.model.get_prediction(imgs, obs, base_policy_actions)

        return predictions, labels, loss

    @staticmethod
    def compute_metrics(predictions, labels):
        """
        Compute classification metrics

        Args:
            predictions: (N,) binary predictions {0, 1}
            labels: (N,) ground truth labels {0, 1}

        Returns:
            dict with accuracy, precision, recall, f1, specificity
        """
        # Convert to numpy for easier computation
        preds = predictions.cpu().numpy() if torch.is_tensor(predictions) else predictions
        labs = labels.cpu().numpy() if torch.is_tensor(labels) else labels

        # Compute confusion matrix components
        tp = ((preds == 1) & (labs == 1)).sum()
        tn = ((preds == 0) & (labs == 0)).sum()
        fp = ((preds == 1) & (labs == 0)).sum()
        fn = ((preds == 0) & (labs == 1)).sum()

        # Accuracy
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0

        # Precision (positive predictive value)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        # Recall (sensitivity, true positive rate)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        # F1 score
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        # Specificity (true negative rate)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        return {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'specificity': float(specificity)
        }
