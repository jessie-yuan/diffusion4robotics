# Copyright (c) Sudeep Dasari, 2023

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import torch, wandb, json, cv2, imageio, os
import numpy as np
from torch.utils.data import DataLoader, IterableDataset
from data4robotics.replay_buffer import IterableWrapper
_TEST_WORKERS = 4


def _build_data_loader(buffer, batch_size, num_workers, is_train=False):
    if is_train and not isinstance(buffer, IterableDataset):
        buffer = IterableWrapper(buffer)

    return DataLoader(buffer, batch_size=batch_size,
                              num_workers=num_workers,
                              shuffle=not isinstance(buffer, IterableDataset),
                              pin_memory=True,
                              persistent_workers=True,
                              drop_last=is_train,  # Only drop last batch for training
                              worker_init_fn= lambda _: np.random.seed())


class DefaultTask:
    def __init__(self, train_buffer, test_buffer, n_cams, obs_dim, ac_dim,
                 batch_size, num_workers):
        self.n_cams, self.obs_dim, self.ac_dim = n_cams, obs_dim, ac_dim
        self.train_loader = _build_data_loader(train_buffer, batch_size, num_workers, 
                                               is_train=True)
        if test_buffer is not None:
            test_workers = min(num_workers, _TEST_WORKERS)
            self.test_loader = _build_data_loader(test_buffer, batch_size, test_workers)
    
    def eval(self, trainer, global_step):
        losses = []
        for batch in self.test_loader:
            with torch.no_grad():
                loss = trainer.training_step(batch, global_step)
                losses.append(loss.item())
        
        mean_val_loss = np.mean(losses)
        print(f'Step: {global_step}\tVal Loss: {mean_val_loss:.4f}')
        if wandb.run is not None:
            wandb.log({'eval/task_loss': mean_val_loss}, step=global_step)


class BCTask(DefaultTask):

    def eval(self, trainer, global_step):
        losses = []
        action_l2, action_lsig = [], []
        for batch in self.test_loader:
            (imgs, obs), actions, mask = batch
            imgs = {k: v.to(trainer.device_id) for k, v in imgs.items()}
            obs, actions, mask = [ar.to(trainer.device_id) for ar in \
                                                           (obs, actions, mask)]

            with torch.no_grad():
                loss = trainer.training_step(batch, global_step)
                losses.append(loss.item())

                # compare predicted actions versus GT
                pred_actions = trainer.model.get_action(imgs, obs)

                # Handle action chunk dimension - squeeze if ac_chunk=1
                if actions.dim() == 3 and actions.shape[1] == 1:
                    actions_squeezed = actions.squeeze(1)
                else:
                    actions_squeezed = actions

                # calculate l2 loss between pred_action and action
                l2_delta = torch.square(pred_actions - actions_squeezed)
                l2_delta = l2_delta.sum(1) / actions_squeezed.shape[1]

                # calculate the % of time the signs agree
                lsig = torch.logical_or(torch.logical_and(actions_squeezed > 0, pred_actions <= 0),
                                        torch.logical_and(actions_squeezed <= 0, pred_actions > 0))
                lsig = lsig.float().sum(1) / actions_squeezed.shape[1]

                # log mean error values
                action_l2.append(l2_delta.mean().item())
                action_lsig.append(lsig.mean().item())

        mean_val_loss = np.mean(losses)
        ac_l2, ac_lsig = np.mean(action_l2), np.mean(action_lsig)
        print(f'Step: {global_step}\tVal Loss: {mean_val_loss:.4f}')
        print(f'Step: {global_step}\tAC L2={ac_l2:.2f}\tAC LSig={ac_lsig:.2f}')

        if wandb.run is not None:
            wandb.log({'eval/task_loss': mean_val_loss,
                       'eval/action_l2': ac_l2,
                       'eval/action_lsig': ac_lsig}, step=global_step)


class ResidualPolicyTask(DefaultTask):
    """Task for residual policy training with base policy actions"""

    def eval(self, trainer, global_step):
        losses = []
        action_l2, action_lsig = [], []
        for batch in self.test_loader:
            (imgs, obs), actions, base_policy_actions = batch
            imgs = {k: v.to(trainer.device_id) for k, v in imgs.items()}
            obs = obs.to(trainer.device_id)
            actions = actions.to(trainer.device_id)
            base_policy_actions = base_policy_actions.to(trainer.device_id)

            with torch.no_grad():
                loss = trainer.training_step(batch, global_step)
                losses.append(loss.item())

                # compare predicted actions versus GT
                pred_actions = trainer.model.get_action(imgs, obs, base_policy_actions=base_policy_actions)

                # Handle action chunk dimension - squeeze if ac_chunk=1
                if actions.dim() == 3 and actions.shape[1] == 1:
                    actions_squeezed = actions.squeeze(1)
                else:
                    actions_squeezed = actions

                # calculate l2 loss between pred_action and action
                l2_delta = torch.square(pred_actions - actions_squeezed)
                l2_delta = l2_delta.sum(1) / actions_squeezed.shape[1]

                # calculate the % of time the signs agree
                lsig = torch.logical_or(torch.logical_and(actions_squeezed > 0, pred_actions <= 0),
                                        torch.logical_and(actions_squeezed <= 0, pred_actions > 0))
                lsig = lsig.float().sum(1) / actions_squeezed.shape[1]

                # log mean error values
                action_l2.append(l2_delta.mean().item())
                action_lsig.append(lsig.mean().item())

        mean_val_loss = np.mean(losses)
        ac_l2, ac_lsig = np.mean(action_l2), np.mean(action_lsig)
        print(f'Step: {global_step}\tVal Loss: {mean_val_loss:.4f}')
        print(f'Step: {global_step}\tAC L2={ac_l2:.2f}\tAC LSig={ac_lsig:.2f}')

        if wandb.run is not None:
            wandb.log({'eval/task_loss': mean_val_loss,
                       'eval/action_l2': ac_l2,
                       'eval/action_lsig': ac_lsig}, step=global_step)


class ClassifierTask(DefaultTask):
    """Task for binary classification with comprehensive metrics"""

    def __init__(self, train_buffer, test_buffer, n_cams, obs_dim, ac_dim,
                 batch_size, num_workers, compute_train_metrics=True, train_eval_batches=10):
        """
        Args:
            train_buffer: training dataset
            test_buffer: test dataset
            n_cams: number of cameras
            obs_dim: observation dimension
            ac_dim: action dimension (unused for classifier)
            batch_size: batch size for training and evaluation
            num_workers: number of dataloader workers
            compute_train_metrics: whether to compute metrics on training set
            train_eval_batches: number of batches to use for train metrics (default: 10)
        """
        super().__init__(train_buffer, test_buffer, n_cams, obs_dim, ac_dim,
                         batch_size, num_workers)
        self.compute_train_metrics = compute_train_metrics
        self.train_eval_batches = train_eval_batches

    def eval(self, trainer, global_step):
        """
        Evaluate classifier on test set (and optionally train set)
        Computes: accuracy, precision, recall, F1, and specificity
        """
        # Evaluate on test set
        test_losses = []
        test_preds, test_labels = [], []

        for batch in self.test_loader:
            predictions, labels, loss = trainer.eval_step(batch)
            test_losses.append(loss.item())
            test_preds.append(predictions)
            test_labels.append(labels)

        # Concatenate all predictions and labels
        test_preds = torch.cat(test_preds)
        test_labels = torch.cat(test_labels)

        # Compute test metrics
        test_metrics = trainer.compute_metrics(test_preds, test_labels)
        mean_test_loss = np.mean(test_losses)

        # Print test metrics
        print(f'\n=== Step {global_step} - Test Metrics ===')
        print(f'Test Loss: {mean_test_loss:.4f}')
        print(f'Accuracy:  {test_metrics["accuracy"]:.4f}')
        print(f'Precision: {test_metrics["precision"]:.4f}')
        print(f'Recall:    {test_metrics["recall"]:.4f}')
        print(f'F1 Score:  {test_metrics["f1"]:.4f}')
        print(f'Specificity: {test_metrics["specificity"]:.4f}')

        # Log to wandb
        log_dict = {
            'eval/test_loss': mean_test_loss,
            'eval/test_accuracy': test_metrics['accuracy'],
            'eval/test_precision': test_metrics['precision'],
            'eval/test_recall': test_metrics['recall'],
            'eval/test_f1': test_metrics['f1'],
            'eval/test_specificity': test_metrics['specificity']
        }

        # Optionally compute train metrics on a subset
        if self.compute_train_metrics:
            train_losses = []
            train_preds, train_labels = [], []
            train_iterator = iter(self.train_loader)

            for i in range(self.train_eval_batches):
                try:
                    batch = next(train_iterator)
                    predictions, labels, loss = trainer.eval_step(batch)
                    train_losses.append(loss.item())
                    train_preds.append(predictions)
                    train_labels.append(labels)
                except StopIteration:
                    break

            if train_preds:
                train_preds = torch.cat(train_preds)
                train_labels = torch.cat(train_labels)
                train_metrics = trainer.compute_metrics(train_preds, train_labels)
                mean_train_loss = np.mean(train_losses)

                # Print train metrics
                print(f'\n=== Train Metrics (subset) ===')
                print(f'Train Loss: {mean_train_loss:.4f}')
                print(f'Accuracy:   {train_metrics["accuracy"]:.4f}')
                print(f'Precision:  {train_metrics["precision"]:.4f}')
                print(f'Recall:     {train_metrics["recall"]:.4f}')
                print(f'F1 Score:   {train_metrics["f1"]:.4f}')
                print(f'Specificity: {train_metrics["specificity"]:.4f}')

                # Add train metrics to log dict
                log_dict.update({
                    'eval/train_loss': mean_train_loss,
                    'eval/train_accuracy': train_metrics['accuracy'],
                    'eval/train_precision': train_metrics['precision'],
                    'eval/train_recall': train_metrics['recall'],
                    'eval/train_f1': train_metrics['f1'],
                    'eval/train_specificity': train_metrics['specificity']
                })

        print('=' * 40 + '\n')

        # Log to wandb
        if wandb.run is not None:
            wandb.log(log_dict, step=global_step)
