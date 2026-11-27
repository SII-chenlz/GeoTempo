# GeoTempo

**GeoTempo is a causal spatiotemporal flow matching model for geometric dynamical systems.** It combines equivariant geometry with causal attention to learn how entities interact and move over time. During generation, the evolving state queries a bounded history to forecast future trajectories from one or more observed frames.

GeoTempo uses a shared geometric node representation for 3D trajectories, including molecular dynamics, periodic materials, and other geometric dynamical systems.

## Installation

Run the following commands from the repository root.

```bash
conda create -n geotempo python=3.11 pip -y
conda activate geotempo
python -m pip install -e .
```

## Data

### Geometric trajectories

Use the `geometric_npz` format. Coordinates `q` are the only required field.

| Field | Description |
| --- | --- |
| `q` | 3D coordinates with shape `[T,N,3]` or `[B,T,N,3]` |
| `mask` | Optional mask for valid nodes |
| `node_types` | Optional node types |
| `frame_interval` | Optional interval between frames, defaults to 1 |

Here, `B` is the number of trajectories, `T` the number of frames, and `N` the number of nodes. Keep node indices consistent within each trajectory. The number of nodes can vary across trajectories.

### Molecular dynamics

GeoTempo supports trajectories stored as `.pt` tensors. For periodic systems with a fixed cell, provide unwrapped coordinates, the simulation cell (`cell`), and the metadata flags `periodic: true` and `unwrapped: true`. Use `pbc` to specify the periodic axes for partially periodic systems.

Use `scripts/prepare_md17.py` to prepare MD17 trajectories.

## Training

Set the data path, history length, training lag, and output directory in `train.yaml`.

```bash
# Single GPU
python train.py --config train.yaml

# Multiple GPUs
torchrun --standalone --nproc-per-node=4 train.py --config train.yaml
```

`training.batch_size` is the global batch size. Activation checkpointing recomputes the spatial MPNN layers during backpropagation to reduce memory use. It is enabled by default for new runs and can be disabled with `training.activation_checkpointing: false`.

Attention uses the efficient backend for supported FP32 CUDA inputs. Periodic graph construction is batched on the GPU for shared orthorhombic cells that satisfy the minimum-image condition. Other cells use ASE.

By default, `training.checkpoint_metric: ema_val_loss` selects `best.pt` by the single-step validation loss under EMA weights.

For the 10-to-10 CMU MoCap Walk and Basketball forecasts, use the configuration below to select the checkpoint by rollout ADE. Every 10 epochs, the EMA model starts from 10 observed frames and predicts 10 frames for each validation trajectory.

```yaml
training:
  checkpoint_metric: rollout_ade
  checkpoint_rollout:
    observed_frames: 10
    frames: 10
    every_epochs: 10
    steps: 20
    method: midpoint
    num_samples: 1
  early_stopping_patience: null
```

Rollout validation starts at the first frame of each validation trajectory and uses `generation.stride` and a fixed sampling seed. The log reports ADE and FDE. Each trajectory needs enough frames for both the observation and forecast. If omitted, `observed_frames` defaults to `generation.history_frames`. A rollout with nonfinite coordinates is marked as failed, and training continues.

`validation_fraction` and `validation_every_epochs` control single-step validation. Learning-rate scheduling and early stopping use the single-step EMA validation loss. Set `early_stopping_patience: null` to disable early stopping. Resuming a run preserves the checkpoint selection settings.

## Inference

Set the checkpoint, input data, and output path in `inference.yaml`.

| Option | Description |
| --- | --- |
| `observed_frames` | Number of input frames |
| `frames` | Number of frames to generate |
| `stride` | Forecast step in units of the dataset frame interval |
| `num_samples` | Number of independent forecasts per input |

```bash
python inference.py --config inference.yaml
```

Start from a single frame or continue an existing trajectory for the requested number of frames.
