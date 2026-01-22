#!/usr/bin/env python3
# Copyright (c) Sudeep Dasari, 2023
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Script to compute class weights for imbalanced binary classification datasets.

Usage:
    python compute_class_weights.py --config-name=finetune_classifier

This will:
1. Load your training dataloader
2. Count positive and negative labels
3. Compute the recommended pos_weight value
4. Print instructions for updating your config

You can then update experiments/agent/classifier.yaml with the computed pos_weight.
"""

import os, hydra, torch
from omegaconf import DictConfig
from data4robotics.utils.class_weights import compute_pos_weight
import data4robotics.misc  # Register custom OmegaConf resolvers

base_path = os.path.dirname(os.path.abspath(__file__))


@hydra.main(config_path=os.path.join(base_path, 'experiments'),
            config_name="finetune_classifier")
def main(cfg: DictConfig):
    print("=" * 60)
    print("Computing class weights for binary classification")
    print("=" * 60)

    # Build task and get training dataloader
    print("\nLoading training data...")
    task = hydra.utils.instantiate(cfg.task, batch_size=cfg.batch_size,
                                             num_workers=cfg.num_workers)

    # Compute pos_weight from training data
    pos_weight = compute_pos_weight(task.train_loader, verbose=True)

    # Print instructions
    print("\n" + "=" * 60)
    print("NEXT STEPS:")
    print("=" * 60)
    print(f"\n1. Update experiments/agent/classifier.yaml:")
    print(f"   Change 'pos_weight: null' to 'pos_weight: {pos_weight:.4f}'")
    print(f"\n2. Or override from command line:")
    print(f"   python finetune.py --config-name=finetune_classifier agent.pos_weight={pos_weight:.4f}")
    print(f"\n3. Or create a new agent config:")
    print(f"   Copy experiments/agent/classifier.yaml to experiments/agent/classifier_weighted.yaml")
    print(f"   and set pos_weight: {pos_weight:.4f}")
    print(f"   Then run: python finetune.py --config-name=finetune_classifier agent=classifier_weighted")
    print("\n" + "=" * 60)


if __name__ == '__main__':
    main()
