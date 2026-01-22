# Residual Policy Usage Guide

This guide explains how to use the residual policy architecture for predicting 7-dimensional action vectors from visual and proprioceptive observations.

## Architecture Overview

The residual policy uses visual encoders (ViT-Base or ResNet) and a shared MLP to process observations, followed by an action predictor MLP that outputs 7-dimensional action vectors:

```
Images → Visual Encoder → Shared MLP (512→512) → Action Predictor MLP → 7D Actions
Observations ↗
```

The model is trained with MSE loss to predict action residuals or corrections.

## Quick Start

### 1. Create Your Dataset

Your dataset should contain:
- Visual observations from one or more cameras
- Proprioceptive observations (e.g., end-effector position, joint angles)
- 7-dimensional action vectors to predict

Use `combine_traj_to_buffer_residual.py` to create a buffer from your trajectories.

### 2. Create Your Task Config

Your task dataloader should return batches in this format:
```python
batch = ((imgs, obs), actions, base_actions)
# imgs: dict of {cam0: (B,C,H,W), cam1: (B,C,H,W), ...}
# obs: (B, obs_dim) proprioceptive observations
# actions: (B, 7) action vectors to predict
# base_actions: (B, 7) base actions)
```

Create a task config in `experiments/task/` (or use the default `residual_policy.yaml`):

```yaml
_target_: data4robotics.task.BCTask
obs_dim: 7  # Adjust based on your observation space
ac_dim: 7   # 7-dimensional actions
n_cams: 2   # Number of cameras

train_buffer:
  _target_: data4robotics.replay_buffer.RobobufReplayBuffer
  buffer_path: ${buffer_path}
  # ... other buffer config
```

### 3. Train the Model

```bash
python finetune.py --config-name=finetune_residual_policy task=<your_task> buffer_path=/path/to/buffer.pkl
```

Or use the default task:

```bash
python finetune.py --config-name=finetune_residual_policy buffer_path=/path/to/buffer.pkl
```

## Transfer Learning from Pretrained Models

Transfer learning allows you to leverage weights from a pretrained action prediction model, which can significantly improve performance and reduce training time. The residual policy supports loading both the visual encoder and the shared MLP from pretrained checkpoints.

### Quick Start with Transfer Learning

**Option 1: Config-based (Recommended)**

Edit `experiments/agent/residual_policy.yaml`:
```yaml
# Transfer learning from pretrained model
pretrained_path: /path/to/pretrained_checkpoint.ckpt
restore_shared_mlp: true  # Set to false to only restore visual features
```

Then train normally:
```bash
python finetune.py --config-name=finetune_residual_policy task=<your_task> buffer_path=/path/to/buffer.pkl
```

**Option 2: Command-line override**
```bash
python finetune.py --config-name=finetune_residual_policy \
    agent.pretrained_path=/path/to/pretrained_checkpoint.ckpt \
    agent.restore_shared_mlp=true \
    buffer_path=/path/to/buffer.pkl \
    task=<your_task>
```

**Option 3: Programmatic**
```python
# After creating the residual policy agent
agent.restore_from_pretrained(
    'path/to/pretrained_checkpoint.ckpt',
    restore_shared_mlp=True
)
```

### What Gets Restored

When you use transfer learning:

1. **Visual Features (Encoder)**: Always restored
   - Pretrained visual representations from action prediction task
   - Typically improves performance significantly

2. **Shared MLP**: Optionally restored (controlled by `restore_shared_mlp`)
   - The intermediate representation layer between visual features and action head
   - Set `restore_shared_mlp=true` to restore it (recommended)
   - Set `restore_shared_mlp=false` to randomly initialize it

3. **Action Predictor Head**: Never restored
   - Always randomly initialized
   - Trained from scratch for your specific action space

### When to Restore Shared MLP

**Restore shared MLP (recommended in most cases):**
- Your residual policy task is related to the original action prediction task
- The pretrained model and residual policy use the same observation space
- You want maximum transfer of learned representations
- You're fine-tuning on a similar robot/task

**Don't restore shared MLP:**
- Your observation space differs significantly from the pretrained model
- You want more flexibility in the intermediate representation
- The shared MLP architectures don't match (will automatically skip)
- You're adapting to a very different robot or task

### Example Output

When loading pretrained weights, you'll see:
```
Loading pretrained weights from: /path/to/checkpoint.ckpt
  ✓ Restored visual features (768 parameters)
  ✓ Restored shared MLP (524800 parameters)
Pretrained weight loading complete!
```

## Training Configuration

You can customize training parameters:

```bash
python finetune.py --config-name=finetune_residual_policy \
    buffer_path=/path/to/buffer.pkl \
    task=<your_task> \
    batch_size=128 \
    lr=0.0001 \
    max_iterations=50000 \
    eval_freq=1000
```

### Key Parameters

- `batch_size`: Number of samples per batch (default: 64)
- `lr`: Learning rate (default: 0.0001)
- `max_iterations`: Total training iterations (default: 11000)
- `eval_freq`: Evaluate every N steps (default: 1000)
- `save_freq`: Save checkpoint every N steps (default: 5000)
- `img_chunk`: Number of image timesteps to use (default: 1)
- `ac_chunk`: Action chunk size (default: 1)

## Evaluation Metrics

The residual policy trainer automatically computes regression metrics during evaluation:

### Available Metrics

**Test Set Metrics** (computed on full test set):
- **MSE**: Mean Squared Error across all action dimensions
- **MAE**: Mean Absolute Error across all action dimensions
- **Per-Dimension MAE**: MAE for each of the 7 action dimensions

### Viewing Metrics

Metrics are:
1. **Printed to console** during evaluation
2. **Logged to WandB** under `eval/test_*` prefixes
3. **Computed at every eval_freq interval** (set in training config)

Example output:
```
=== Step 1000 - Test Metrics ===
Test Loss (MSE): 0.0042
MAE: 0.0521
Per-dimension MAE:
  Dimension 0: 0.0412
  Dimension 1: 0.0389
  Dimension 2: 0.0567
  Dimension 3: 0.0623
  Dimension 4: 0.0498
  Dimension 5: 0.0551
  Dimension 6: 0.0611
========================================
```

## Files Structure

### Core Implementation
- `data4robotics/models/residual_policy.py` - Action predictor MLP head
- `data4robotics/residual_policy_agent.py` - Full residual policy agent (encoder + head)
- `data4robotics/trainers/residual_policy.py` - Training logic with MSE loss and metrics

### Configuration
- `experiments/agent/residual_policy.yaml` - Agent config
- `experiments/agent/policy/action_predictor.yaml` - Action predictor head config
- `experiments/trainer/residual_policy.yaml` - Trainer config
- `experiments/task/residual_policy.yaml` - Default task config
- `experiments/finetune_residual_policy.yaml` - Main training config

### Scripts
- `finetune.py` - Main training script
- `combine_traj_to_buffer_residual.py` - Convert trajectories to buffer

## Inference

After training, use the model for inference:

```python
import torch
from hydra import initialize, compose
from hydra.utils import instantiate

# Load trained model
with initialize(config_path="experiments"):
    cfg = compose(config_name="finetune_residual_policy")
    agent = instantiate(cfg.agent)

# Load checkpoint
checkpoint = torch.load("path/to/checkpoint.ckpt")
agent.load_state_dict(checkpoint['model'])
agent.eval()

# Prepare inputs
imgs = {f'cam{i}': torch.randn(1, 3, 224, 224) for i in range(n_cams)}
obs = torch.randn(1, obs_dim)

# Get action prediction
with torch.no_grad():
    action = agent.get_action(imgs, obs)

print(f"Predicted action: {action}")
```

## Example: Complete Workflow with Transfer Learning

This example shows the full workflow from data preparation to training with transfer learning:

```bash
# 1. Create buffer from trajectories (if needed)
python combine_traj_to_buffer_residual.py \
    --hdf5_dir /path/to/hdf5_demos \
    --output_path /path/to/buffer.pkl \
    --intervention_labels_file /path/to/intervention_labels.json

# 2. Update agent config with pretrained weights (optional)
# Edit experiments/agent/residual_policy.yaml:
#   pretrained_path: /path/to/pretrained_checkpoint.ckpt
#   restore_shared_mlp: true

# 3. Train with transfer learning
python finetune.py --config-name=finetune_residual_policy \
    agent.pretrained_path=/path/to/pretrained_checkpoint.ckpt \
    agent.restore_shared_mlp=true \
    buffer_path=/path/to/buffer.pkl \
    task=residual_policy \
    batch_size=128 \
    lr=0.0001 \
    max_iterations=20000

# 4. Monitor training on WandB
# Check the project: data_proj_residual_policy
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
Test Loss (MSE): 0.0042
MAE: 0.0521
========================================
```

## Customization

### Using Different Visual Encoders

The default uses the `robomimic` features. To use a different encoder, modify the agent config:

```yaml
defaults:
  - features: vit_base  # or resnet18, resnet50, etc.
  - policy: action_predictor
  - _self_
```

### Adjusting Action Predictor Architecture

Edit `experiments/agent/policy/action_predictor.yaml`:

```yaml
_target_: data4robotics.models.residual_policy.ActionPredictor
in_dim: ${index:${agent.shared_mlp}, -1}
hidden_dim: 512  # Increase for more capacity
num_hidden_layers: 3  # Add more layers
```

### Changing Shared MLP Architecture

Edit `experiments/agent/residual_policy.yaml`:

```yaml
shared_mlp: [1024, 1024]  # Larger intermediate representations
dropout: 0.3  # Adjust dropout rate
```

## Tips

1. **Use transfer learning**: Loading pretrained weights (both visual features and shared MLP) from a related action prediction model typically improves performance significantly
2. **Start with restore_shared_mlp=true**: In most cases, restoring both visual features and shared MLP gives best results
3. **Monitor per-dimension MAE**: Some action dimensions may be harder to predict than others
4. **Tune learning rate**: Try values between 1e-5 and 1e-3 based on convergence
5. **Check for overfitting**: If test loss plateaus while train loss decreases, consider:
   - Adding more dropout
   - Using data augmentation
   - Reducing model capacity
   - Collecting more training data
6. **Scale matters**: Normalize your action space if dimensions have very different scales
7. **Visual features**: The visual encoder is crucial - ensure images are properly preprocessed

## Troubleshooting

**High MSE/MAE:**
- Check if actions are properly normalized/scaled
- Verify the observation space matches what the model expects
- Ensure buffer contains correct action labels
- Try using transfer learning from a pretrained model
- Increase model capacity (larger hidden_dim, more layers)

**Training loss not decreasing:**
- Verify your actions are correct (should be 7-dimensional vectors)
- Check if learning rate is appropriate (try 1e-4 to 1e-3)
- Ensure batch size isn't too small (try 64-128)
- Use transfer learning if training from scratch

**Pretrained weights not loading:**
- Check that the checkpoint path is correct
- Verify the checkpoint file exists and is readable
- If shared MLP fails to load, the architectures may not match - this is OK, only visual features will be restored
- Look for the ✓/✗ symbols in the loading output to see what was restored

**Shared MLP architecture mismatch:**
- This happens when the pretrained model has different shared_mlp dimensions
- Set `restore_shared_mlp=false` to only restore visual features
- Or adjust your shared_mlp config to match the pretrained model

**Poor performance on specific action dimensions:**
- Check per-dimension MAE to identify problematic dimensions
- Verify those action dimensions are properly scaled in your data
- Consider dimension-specific loss weighting (requires code modification)
- Ensure sufficient training data for those action types

**Model overfitting:**
- Increase dropout rate (try 0.3 or 0.4)
- Add data augmentation (edit train_transform)
- Reduce model capacity (smaller hidden_dim, fewer layers)
- Collect more diverse training data

## Advanced Usage

### Multi-timestep Input

To use multiple image timesteps (temporal context):

```bash
python finetune.py --config-name=finetune_residual_policy \
    img_chunk=4 \
    buffer_path=/path/to/buffer.pkl
```

This uses the current frame plus 3 previous frames.

### Action Chunking

To predict multiple future actions at once:

```bash
python finetune.py --config-name=finetune_residual_policy \
    ac_chunk=10 \
    buffer_path=/path/to/buffer.pkl
```

Note: This requires modifying the action predictor output dimension.

### Custom Observation Space

If your observations have a different structure, create a custom task config:

```yaml
_target_: data4robotics.task.BCTask
obs_dim: 14  # e.g., 3 pos + 4 quat + 1 gripper + 6 joints
ac_dim: 7
# ... rest of config
```

## Comparing with Other Approaches

### Residual Policy vs. Standard Behavior Cloning

**Residual Policy:**
- Predicts action corrections/residuals
- Useful when you have a base policy and want to learn corrections
- Can leverage pre-trained models effectively

**Standard BC (finetune.yaml):**
- Predicts full actions directly
- Uses probabilistic action distributions (Gaussian Mixture)
- More suitable for learning policies from scratch

### Residual Policy vs. Classifier

**Residual Policy:**
- Outputs continuous 7D action vectors
- Uses MSE loss
- For control/action prediction tasks

**Classifier (finetune_classifier.yaml):**
- Outputs binary predictions (0 or 1)
- Uses BCE loss with optional class weighting
- For success/failure or intervention detection tasks

Choose based on your task requirements.
