# Binary Classifier Usage Guide

This guide explains how to use the binary classifier architecture for success/failure prediction tasks.

## Architecture Overview

The classifier uses the same visual encoder (ViT-Base) and shared MLP as the action prediction model, but replaces the action head with a binary classifier:

```
Images → ViT-Base → Shared MLP (512→512) → Binary Classifier → BCE Loss
```

## Quick Start

### 1. Create Your Task Config

Your task dataloader should return batches in this format:
```python
batch = ((imgs, obs), labels, base_actions)
# imgs: dict of {cam0: (B,C,H,W), cam1: (B,C,H,W), ...}
# obs: (B, obs_dim)
# labels: (B,) binary labels {0, 1}
```

### 2. Train Without Class Weighting (Balanced Dataset)

If your dataset has roughly equal positive and negative labels:

```bash
python finetune.py --config-name=finetune_classifier task=<your_task>
```

### 3. Train With Class Weighting (Imbalanced Dataset)

If you have more negative (0) labels than positive (1) labels:

#### Step A: Compute Class Weights

```bash
python compute_class_weights.py --config-name=finetune_classifier task=<your_task>
```

This will output something like:
```
Class distribution:
  Negative (0): 9,000 (90.00%)
  Positive (1): 1,000 (10.00%)
  Imbalance ratio: 9.00:1
  Recommended pos_weight: 9.0000
```

#### Step B: Use the Computed Weight

**Option 1: Update config file**
Edit `experiments/agent/classifier.yaml`:
```yaml
pos_weight: 9.0  # Change from null
```

**Option 2: Override from command line**
```bash
python finetune.py --config-name=finetune_classifier agent.pos_weight=9.0 task=<your_task>
```

**Option 3: Create weighted agent config**
```bash
cp experiments/agent/classifier.yaml experiments/agent/classifier_weighted.yaml
# Edit classifier_weighted.yaml and set pos_weight: 9.0
python finetune.py --config-name=finetune_classifier agent=classifier_weighted task=<your_task>
```

## Understanding pos_weight

The `pos_weight` parameter weights the loss for positive class predictions:

- **No weighting** (`pos_weight=null`): Treats all samples equally
- **pos_weight = num_negatives / num_positives**: Balances the effective loss contribution from each class

### Example:
If you have 90% negative labels and 10% positive labels:
- Without weighting: The model sees 9× more negative examples and may predict mostly 0s
- With `pos_weight=9.0`: Each positive example contributes 9× more to the loss, balancing the training signal

## Evaluation Metrics

The classifier automatically computes comprehensive metrics during evaluation:

### Available Metrics

**Test Set Metrics** (computed on full test set):
- **Accuracy**: Overall correctness (TP + TN) / Total
- **Precision**: Positive predictive value TP / (TP + FP)
- **Recall**: Sensitivity or true positive rate TP / (TP + FN)
- **F1 Score**: Harmonic mean of precision and recall
- **Specificity**: True negative rate TN / (TN + FP)

**Training Set Metrics** (optional, computed on subset):
- Same metrics as test set, but on a sample of training data
- Use `compute_train_metrics: true` in your task config to enable
- Set `train_eval_batches` to control how many batches to evaluate (default: 10)

### Viewing Metrics

Metrics are:
1. **Printed to console** during evaluation
2. **Logged to WandB** under `eval/test_*` and `eval/train_*` prefixes
3. **Computed at every eval_freq interval** (set in training config)

Example output:
```
=== Step 1000 - Test Metrics ===
Test Loss: 0.3421
Accuracy:  0.8750
Precision: 0.8333
Recall:    0.9091
F1 Score:  0.8696
Specificity: 0.8462

=== Train Metrics (subset) ===
Train Loss: 0.2156
Accuracy:   0.9200
Precision:  0.9000
Recall:     0.9474
F1 Score:   0.9231
Specificity: 0.8889
========================================
```

### Configuring Metrics

To enable train metrics evaluation, update your task config (e.g., `experiments/task/intervention_classifier.yaml`):

```yaml
_target_: data4robotics.task.ClassifierTask
compute_train_metrics: true   # Enable train metrics
train_eval_batches: 10        # Evaluate on 10 train batches (adjust for speed/accuracy)
obs_dim: 9
ac_dim: 1
n_cams: 2
# ... rest of config
```

**Note**: Train metrics are computed on a subset for efficiency. Increase `train_eval_batches` for more accurate train metrics, but evaluation will take longer.

## Files Structure

### Core Implementation
- `data4robotics/models/classifier.py` - Binary classifier head
- `data4robotics/classifier_agent.py` - Full classifier agent (encoder + head)
- `data4robotics/trainers/classifier.py` - Training logic with metrics computation
- `data4robotics/task.py` - ClassifierTask for comprehensive evaluation

### Utilities
- `data4robotics/utils/class_weights.py` - Functions to compute class weights

### Configuration
- `experiments/agent/classifier.yaml` - Agent config
- `experiments/agent/policy/binary_classifier.yaml` - Classifier head config
- `experiments/trainer/classifier.yaml` - Trainer config
- `experiments/finetune_classifier.yaml` - Main training config

### Scripts
- `finetune.py` - Main training script
- `compute_class_weights.py` - Compute pos_weight from your data
- `test_classifier.py` - Test the architecture

## Inference

After training, use the model for inference:

```python
import torch
from hydra import initialize, compose
from hydra.utils import instantiate

# Load trained model
with initialize(config_path="experiments"):
    cfg = compose(config_name="finetune_classifier")
    agent = instantiate(cfg.agent)

# Load checkpoint
checkpoint = torch.load("path/to/checkpoint.ckpt")
agent.load_state_dict(checkpoint['model'])
agent.eval()

# Prepare inputs
imgs = {f'cam{i}': torch.randn(1, 3, 224, 224) for i in range(n_cams)}
obs = torch.randn(1, obs_dim)

# Get predictions
with torch.no_grad():
    # Binary prediction (0 or 1)
    prediction = agent.get_prediction(imgs, obs)

    # Probability for positive class
    probability = agent.get_probabilities(imgs, obs)

print(f"Prediction: {prediction.item()}")
print(f"Probability: {probability.item():.4f}")
```

## Transfer Learning from Pretrained Models

Transfer learning allows you to leverage weights from a pretrained action prediction model, which can significantly improve performance and reduce training time. The classifier supports loading both the visual encoder (ViT-Base) and the shared MLP from pretrained checkpoints.

### Quick Start with Transfer Learning

**Option 1: Config-based (Recommended)**

Edit `experiments/agent/classifier.yaml`:
```yaml
# Transfer learning from pretrained model
pretrained_path: /path/to/pretrained_checkpoint.ckpt
restore_shared_mlp: true  # Set to false to only restore visual features
```

Then train normally:
```bash
python finetune.py --config-name=finetune_classifier task=<your_task>
```

**Option 2: Command-line override**
```bash
python finetune.py --config-name=finetune_classifier \
    agent.pretrained_path=/path/to/pretrained_checkpoint.ckpt \
    agent.restore_shared_mlp=true \
    task=<your_task>
```

**Option 3: Programmatic**
```python
# After creating the classifier agent
agent.restore_from_pretrained(
    'path/to/pretrained_checkpoint.ckpt',
    restore_shared_mlp=True
)
```

### What Gets Restored

When you use transfer learning:

1. **Visual Features (ViT-Base)**: Always restored
   - Pretrained visual representations from action prediction task
   - Typically improves performance significantly

2. **Shared MLP**: Optionally restored (controlled by `restore_shared_mlp`)
   - The intermediate representation layer between visual features and task head
   - Set `restore_shared_mlp=true` to restore it
   - Set `restore_shared_mlp=false` to randomly initialize it

3. **Classifier Head**: Never restored
   - Always randomly initialized
   - Trained from scratch for your classification task

### When to Restore Shared MLP

**Restore shared MLP (recommended in most cases):**
- Your classification task is related to the original action prediction task
- The pretrained model and classifier use the same observation space
- You want maximum transfer of learned representations

**Don't restore shared MLP:**
- Your observation space differs significantly from the pretrained model
- You want more flexibility in the intermediate representation
- The shared MLP architectures don't match (will automatically skip)

### Example Output

When loading pretrained weights, you'll see:
```
Loading pretrained weights from: /path/to/checkpoint.ckpt
  ✓ Restored visual features (768 parameters)
  ✓ Restored shared MLP (524800 parameters)
Pretrained weight loading complete!
```

### Legacy Method (Visual Features Only)

For backward compatibility, the old method still works:
```python
agent.restore_features('path/to/pretrained_checkpoint.ckpt')
```

Or in features config (`experiments/agent/features/vit_base.yaml`):
```yaml
restore_path: 'path/to/pretrained_checkpoint.ckpt'
```

Note: This only restores visual features, not the shared MLP.

## Tips

1. **Always check class distribution first**: Run `compute_class_weights.py` to understand your data
2. **Start with computed pos_weight**: Use the recommended value from the script
3. **Use transfer learning**: Loading pretrained weights (both visual features and shared MLP) from an action prediction model typically improves performance significantly
4. **Monitor comprehensive metrics**: The classifier automatically tracks accuracy, precision, recall, F1, and specificity for both test and train sets
5. **Watch for overfitting**: Compare train vs test metrics - large gaps indicate overfitting
6. **Precision vs Recall trade-off**: Adjust pos_weight to balance precision and recall based on your application needs
7. **Check specificity**: Important for imbalanced datasets to ensure the model isn't just predicting the majority class
8. **Start with restore_shared_mlp=true**: In most cases, restoring both visual features and shared MLP gives best results

## Example: Complete Workflow with Transfer Learning

This example shows the full workflow including transfer learning and class weighting:

```bash
# 1. Check class distribution
python compute_class_weights.py --config-name=finetune_classifier task=my_task
# Output: Recommended pos_weight: 4.0

# 2. Update agent config with pretrained weights
# Edit experiments/agent/classifier.yaml:
#   pretrained_path: /path/to/pretrained_checkpoint.ckpt
#   restore_shared_mlp: true
#   pos_weight: 4.0

# 3. Train with transfer learning
python finetune.py --config-name=finetune_classifier task=my_task

# Or override from command line:
python finetune.py --config-name=finetune_classifier \
    agent.pretrained_path=/path/to/pretrained_checkpoint.ckpt \
    agent.restore_shared_mlp=true \
    agent.pos_weight=4.0 \
    task=my_task \
    batch_size=64 \
    lr=0.0001
```

During training, you'll see:
```
Loading pretrained weights from: /path/to/checkpoint.ckpt
  ✓ Restored visual features (768 parameters)
  ✓ Restored shared MLP (524800 parameters)
Pretrained weight loading complete!

Starting at Global Step 0
...
=== Step 1000 - Test Metrics ===
Test Loss: 0.3421
Accuracy:  0.8750
Precision: 0.8333
Recall:    0.9091
F1 Score:  0.8696
Specificity: 0.8462
```

## Troubleshooting

**Model predicts all 0s or all 1s:**
- Check class distribution with `compute_class_weights.py`
- Ensure pos_weight is set correctly for imbalanced data
- Try adjusting learning rate (typically 1e-4 to 1e-3)
- If using transfer learning, verify pretrained weights loaded successfully

**Training loss not decreasing:**
- Verify your labels are correct (should be 0 or 1)
- Check if features are frozen (they shouldn't be for finetuning)
- Ensure batch size isn't too small
- Try using transfer learning if training from scratch

**Poor performance on minority class:**
- Increase pos_weight beyond the computed value
- Use data augmentation for the minority class
- Consider collecting more positive examples
- Ensure transfer learning is enabled for better representations

**Pretrained weights not loading:**
- Check that the checkpoint path is correct
- Verify the checkpoint file exists and is readable
- If shared MLP fails to load, the architectures may not match - this is OK, only visual features will be restored
- Look for the ✓/✗ symbols in the loading output to see what was restored

**Shared MLP architecture mismatch:**
- This happens when the pretrained model has different shared_mlp dimensions
- Set `restore_shared_mlp=false` to only restore visual features
- Or adjust your shared_mlp config to match the pretrained model
