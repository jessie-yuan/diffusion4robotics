#!/usr/bin/env python3
# Copyright (c) Sudeep Dasari, 2023
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Simple test script to verify the classifier architecture works
"""

import torch
from data4robotics.models.classifier import BinaryClassifier
from data4robotics.classifier_agent import ClassifierAgent
from data4robotics.models.vit import vit_base_patch16


def test_binary_classifier():
    """Test the binary classifier head"""
    print("Testing BinaryClassifier...")
    in_dim = 512
    batch_size = 4

    classifier = BinaryClassifier(in_dim=in_dim)
    features = torch.randn(batch_size, in_dim)

    # Test forward pass
    logits = classifier(features)
    assert logits.shape == (batch_size,), f"Expected shape ({batch_size},), got {logits.shape}"

    # Test predictions
    preds = classifier.get_prediction(features)
    assert preds.shape == (batch_size,), f"Expected shape ({batch_size},), got {preds.shape}"
    assert torch.all((preds == 0) | (preds == 1)), "Predictions should be binary"

    # Test probabilities
    probs = classifier.get_probabilities(features)
    assert probs.shape == (batch_size,), f"Expected shape ({batch_size},), got {probs.shape}"
    assert torch.all((probs >= 0) & (probs <= 1)), "Probabilities should be in [0, 1]"

    print("✓ BinaryClassifier passed all tests")


def test_classifier_agent():
    """Test the full classifier agent"""
    print("\nTesting ClassifierAgent...")
    batch_size = 2
    n_cams = 2
    img_size = 224
    obs_dim = 10

    # Create dummy ViT features
    vit = vit_base_patch16(img_size=img_size, use_cls=True)

    # Create classifier head
    classifier = BinaryClassifier(in_dim=512)

    # Create classifier agent WITHOUT class weighting
    agent = ClassifierAgent(
        features=vit,
        classifier=classifier,
        shared_mlp=[512, 512],
        odim=obs_dim,
        n_cams=n_cams,
        use_obs=True,
        dropout=0.2
    )

    # Create dummy inputs
    imgs = {f'cam{i}': torch.randn(batch_size, 3, img_size, img_size)
            for i in range(n_cams)}
    obs = torch.randn(batch_size, obs_dim)
    labels = torch.randint(0, 2, (batch_size,))

    # Test forward pass (training)
    loss = agent(imgs, obs, labels)
    assert loss.item() >= 0, "Loss should be non-negative"
    assert not torch.isnan(loss), "Loss should not be NaN"

    # Test prediction
    preds = agent.get_prediction(imgs, obs)
    assert preds.shape == (batch_size,), f"Expected shape ({batch_size},), got {preds.shape}"
    assert torch.all((preds == 0) | (preds == 1)), "Predictions should be binary"

    # Test probabilities
    probs = agent.get_probabilities(imgs, obs)
    assert probs.shape == (batch_size,), f"Expected shape ({batch_size},), got {probs.shape}"
    assert torch.all((probs >= 0) & (probs <= 1)), "Probabilities should be in [0, 1]"

    print("✓ ClassifierAgent passed all tests")


def test_class_weighting():
    """Test class weighting functionality"""
    print("\nTesting class weighting...")
    batch_size = 4
    n_cams = 1
    img_size = 224
    obs_dim = 10

    # Create dummy ViT features
    vit = vit_base_patch16(img_size=img_size, use_cls=True)

    # Create classifier head
    classifier = BinaryClassifier(in_dim=512)

    # Create classifier agent WITH class weighting
    pos_weight = 5.0  # Simulate 5:1 imbalance
    agent_weighted = ClassifierAgent(
        features=vit,
        classifier=classifier,
        shared_mlp=[512, 512],
        odim=obs_dim,
        n_cams=n_cams,
        use_obs=True,
        dropout=0.2,
        pos_weight=pos_weight
    )

    # Create agent WITHOUT class weighting for comparison
    vit2 = vit_base_patch16(img_size=img_size, use_cls=True)
    classifier2 = BinaryClassifier(in_dim=512)
    agent_unweighted = ClassifierAgent(
        features=vit2,
        classifier=classifier2,
        shared_mlp=[512, 512],
        odim=obs_dim,
        n_cams=n_cams,
        use_obs=True,
        dropout=0.2,
        pos_weight=None
    )

    # Copy weights to make them identical
    agent_unweighted.load_state_dict(agent_weighted.state_dict())

    # Create imbalanced batch (3 negatives, 1 positive)
    imgs = {f'cam{i}': torch.randn(batch_size, 3, img_size, img_size)
            for i in range(n_cams)}
    obs = torch.randn(batch_size, obs_dim)
    labels = torch.tensor([0, 0, 0, 1])  # Imbalanced: 3 negatives, 1 positive

    # Compute losses
    loss_weighted = agent_weighted(imgs, obs, labels)
    loss_unweighted = agent_unweighted(imgs, obs, labels)

    # Verify pos_weight is set correctly
    assert agent_weighted.pos_weight is not None, "pos_weight should be set"
    assert agent_weighted.pos_weight.item() == pos_weight, f"pos_weight should be {pos_weight}"
    assert agent_unweighted.pos_weight is None, "pos_weight should be None for unweighted"

    # Both losses should be valid
    assert loss_weighted.item() >= 0, "Weighted loss should be non-negative"
    assert loss_unweighted.item() >= 0, "Unweighted loss should be non-negative"
    assert not torch.isnan(loss_weighted), "Weighted loss should not be NaN"
    assert not torch.isnan(loss_unweighted), "Unweighted loss should not be NaN"

    print(f"  Unweighted loss: {loss_unweighted.item():.4f}")
    print(f"  Weighted loss: {loss_weighted.item():.4f}")
    print("✓ Class weighting test passed")


def test_with_temporal_images():
    """Test with temporal image stacking"""
    print("\nTesting with temporal images...")
    batch_size = 2
    n_cams = 1
    img_size = 224
    obs_dim = 10
    imgs_per_cam = 3  # Stack 3 temporal frames

    # Create dummy ViT features
    vit = vit_base_patch16(img_size=img_size, use_cls=True)

    # Create classifier head
    classifier = BinaryClassifier(in_dim=512)

    # Create classifier agent
    agent = ClassifierAgent(
        features=vit,
        classifier=classifier,
        shared_mlp=[512, 512],
        odim=obs_dim,
        n_cams=n_cams,
        use_obs=True,
        imgs_per_cam=imgs_per_cam,
        dropout=0.2
    )

    # Create dummy inputs with temporal dimension
    imgs = {f'cam{i}': torch.randn(batch_size, imgs_per_cam, 3, img_size, img_size)
            for i in range(n_cams)}
    obs = torch.randn(batch_size, obs_dim)
    labels = torch.randint(0, 2, (batch_size,))

    # Test forward pass
    loss = agent(imgs, obs, labels)
    assert loss.item() >= 0, "Loss should be non-negative"

    # Test prediction
    preds = agent.get_prediction(imgs, obs)
    assert preds.shape == (batch_size,), f"Expected shape ({batch_size},), got {preds.shape}"

    print("✓ Temporal images test passed")


if __name__ == "__main__":
    print("Running classifier architecture tests...\n")
    test_binary_classifier()
    test_classifier_agent()
    test_class_weighting()
    test_with_temporal_images()
    print("\n✅ All tests passed!")
