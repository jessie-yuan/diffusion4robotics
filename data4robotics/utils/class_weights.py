# Copyright (c) Sudeep Dasari, 2023
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import torch
import numpy as np
from tqdm import tqdm


def compute_pos_weight_fast(dataset, verbose=True):
    """
    Fast computation of positive class weight directly from buffer without loading images.

    Args:
        dataset: RobobufReplayBuffer or ClassifierReplayBuffer instance
        verbose: whether to print progress

    Returns:
        pos_weight: float, the weight for positive class (num_neg / num_pos)
    """
    num_positives = 0
    num_negatives = 0

    # Access labels directly from the buffer's internal storage
    # s_a_mask contains ((i_t, o_t), a_t, loss_mask) tuples
    # where a_t contains the labels (for classifier buffers)
    iterator = tqdm(dataset.s_a_mask, desc="Computing class weights") if verbose else dataset.s_a_mask

    for _, a_t, _ in iterator:
        # a_t is a numpy array with shape (ac_chunk, ac_dim)
        # For binary classification with ac_chunk=1, ac_dim=1
        label = a_t.flatten()[0]  # Get the first (and only) label

        if label == 1:
            num_positives += 1
        else:
            num_negatives += 1

    if num_positives == 0:
        raise ValueError("No positive samples found in dataset!")
    if num_negatives == 0:
        raise ValueError("No negative samples found in dataset!")

    pos_weight = num_negatives / num_positives

    if verbose:
        total = num_positives + num_negatives
        print(f"\nClass distribution:")
        print(f"  Negative (0): {num_negatives:,} ({100*num_negatives/total:.2f}%)")
        print(f"  Positive (1): {num_positives:,} ({100*num_positives/total:.2f}%)")
        print(f"  Imbalance ratio: {num_negatives/num_positives:.2f}:1")
        print(f"  Recommended pos_weight: {pos_weight:.4f}")

    return pos_weight


def compute_pos_weight(dataloader, verbose=True):
    """
    Compute the positive class weight for imbalanced binary classification.

    This computes pos_weight = num_negatives / num_positives, which is used
    in F.binary_cross_entropy_with_logits to weight the positive class loss.

    Args:
        dataloader: PyTorch dataloader that yields batches of ((imgs, obs), labels)
                   where labels are binary {0, 1}
        verbose: whether to print progress

    Returns:
        pos_weight: float, the weight for positive class (num_neg / num_pos)

    Example:
        >>> train_loader = ...
        >>> pos_weight = compute_pos_weight(train_loader)
        >>> print(f"Positive class weight: {pos_weight:.4f}")
        >>> # Use in agent config:
        >>> agent = ClassifierAgent(..., pos_weight=pos_weight)
    """
    # Try to use fast method if dataset is accessible
    dataset = None
    if hasattr(dataloader, 'dataset'):
        dataset = dataloader.dataset
        # Handle IterableWrapper case
        if hasattr(dataset, 'wrapped') and hasattr(dataset.wrapped, 's_a_mask'):
            dataset = dataset.wrapped
        elif not hasattr(dataset, 's_a_mask'):
            dataset = None

    if dataset is not None:
        if verbose:
            print("Using fast method (direct buffer access, no image loading)...")
        return compute_pos_weight_fast(dataset, verbose)

    # Fallback to slow method (loads all images)
    if verbose:
        print("Warning: Using slow method (loading all images). This may take a while...")

    num_positives = 0
    num_negatives = 0

    iterator = tqdm(dataloader, desc="Computing class weights") if verbose else dataloader

    for batch in iterator:
        _, labels = batch  # batch is ((imgs, obs), labels)
        labels = labels.cpu().numpy() if torch.is_tensor(labels) else labels

        num_positives += np.sum(labels == 1)
        num_negatives += np.sum(labels == 0)

    if num_positives == 0:
        raise ValueError("No positive samples found in dataset!")
    if num_negatives == 0:
        raise ValueError("No negative samples found in dataset!")

    pos_weight = num_negatives / num_positives

    if verbose:
        total = num_positives + num_negatives
        print(f"\nClass distribution:")
        print(f"  Negative (0): {num_negatives:,} ({100*num_negatives/total:.2f}%)")
        print(f"  Positive (1): {num_positives:,} ({100*num_positives/total:.2f}%)")
        print(f"  Imbalance ratio: {num_negatives/num_positives:.2f}:1")
        print(f"  Recommended pos_weight: {pos_weight:.4f}")

    return pos_weight


def compute_class_weights_from_labels(labels):
    """
    Compute positive class weight from a list or array of labels.

    Args:
        labels: array-like of binary labels {0, 1}

    Returns:
        pos_weight: float, the weight for positive class
    """
    labels = np.asarray(labels)
    num_positives = np.sum(labels == 1)
    num_negatives = np.sum(labels == 0)

    if num_positives == 0:
        raise ValueError("No positive samples found!")
    if num_negatives == 0:
        raise ValueError("No negative samples found!")

    pos_weight = num_negatives / num_positives

    total = num_positives + num_negatives
    print(f"Class distribution:")
    print(f"  Negative (0): {num_negatives:,} ({100*num_negatives/total:.2f}%)")
    print(f"  Positive (1): {num_positives:,} ({100*num_positives/total:.2f}%)")
    print(f"  Recommended pos_weight: {pos_weight:.4f}")

    return pos_weight
