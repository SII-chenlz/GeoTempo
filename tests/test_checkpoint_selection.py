"""Checkpoint selection through the training entry point and EMA rollout."""

import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml

from molrelay._training.engine import main as train
from molrelay.checkpoint import restore_recipe
from molrelay.experiment import Experiment


class VelocityField(torch.nn.Module):
    centering = 'none'

    def __init__(self, unstable=False):
        super().__init__()
        self.velocity = torch.nn.Parameter(torch.tensor(0.))
        self.unstable = unstable

    def encode_history(self, q, *args):
        return q[:, -1, 0, 0]

    def predict_cached(self, q, s, cache):
        field = torch.zeros_like(q)
        field[..., 0] = self.velocity
        if self.unstable and self.velocity < .7:
            # Only the second clip fails, on rank 1 of the distributed fixture.
            field[cache == 4.] = float('nan')
        return field


class SelectionExperiment(Experiment):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = VelocityField()

    def loss(self, model, batch, generator):
        target = 1. if model.training else 0.
        return (model.velocity - target).square(), len(batch['q'])


class UnstableExperiment(SelectionExperiment):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model.unstable = True


def config_for(tmp_path, *, metric='rollout_ade', epochs=3):
    for split, speeds in [('train', [1.]), ('validation', [1., 2., 3.]), ('test', [100.])]:
        q = np.zeros((len(speeds), 7, 1, 3), dtype=np.float32)
        q[..., 0] = np.array(speeds)[:, None, None] * np.arange(7)[None, :, None]
        if split == 'validation':
            # These extra frames would change the score if later windows were sampled.
            q = np.pad(q, ((0, 0), (0, 2), (0, 0), (0, 0)), constant_values=100.)
        np.savez(tmp_path/f'{split}.npz', q=q)
    training = dict(epochs=epochs, batch_size=2, dtype='float64', device='cpu', seed=23,
                    ema_decay=.1, learning_rate=.25, weight_decay=0.,
                    validation_fraction=.1, validation_every_epochs=2, scheduler_patience=0)
    if metric is not None:
        training.update(checkpoint_metric=metric, checkpoint_rollout=dict(
            observed_frames=2, frames=2, every_epochs=1, steps=1, method='euler', num_samples=2))
    return dict(data=dict(format='geometric_npz', path='.', files={
                    split: [f'{split}.npz'] for split in ('train', 'validation', 'test')}),
                output='run', flow=dict(reference_scale=.01),
                generation=dict(history_frames=2, stride=2), training=training)


def run(tmp_path, config, adapter=SelectionExperiment, *args):
    path = tmp_path/'train.yaml'
    path.write_text(yaml.safe_dump(config))
    train(adapter, ['--config', str(path), *args], restore_recipe=restore_recipe)


def checkpoint(tmp_path, output, name='best'):
    return torch.load(tmp_path/output/f'{name}.pt', weights_only=True)


def test_metric_selects_different_weights_and_preserves_training_policy(tmp_path):
    config = config_for(tmp_path, metric=None)
    run(tmp_path, config)
    loss_best = checkpoint(tmp_path, 'run')
    loss_last = checkpoint(tmp_path, 'run', 'last')
    assert loss_best['completed_epochs'] == 1

    rollout = config_for(tmp_path)
    rollout['output'] = 'rollout'
    run(tmp_path, rollout)
    best = checkpoint(tmp_path, 'rollout')
    assert best['completed_epochs'] == 3
    assert best['best'] == best['metrics']['ema_rollout_ade']
    assert best['metrics']['ema_rollout_fde'] > best['best']
    assert 'ema_validation' not in best['metrics']
    assert best['scheduler'] == loss_last['scheduler']
    assert best['early_stopping'] == loss_last['early_stopping']
    torch.testing.assert_close(best['ema_model'], loss_last['ema_model'], atol=0, rtol=0)
    log = (tmp_path/'rollout'/'loss.log').read_text()
    assert 'selection_metric=rollout_ade' in log and 'ema_rollout_fde=' in log


def test_resume_keeps_best_and_replays_fixed_seed_rollout(tmp_path):
    config = config_for(tmp_path)
    run(tmp_path, config)
    full = checkpoint(tmp_path, 'run')

    config['output'] = 'resumed'
    config['training']['epochs'] = 2
    run(tmp_path, config)
    previous = checkpoint(tmp_path, 'resumed')
    assert previous['best'] > full['best']
    config['training'] = {'epochs': 3}
    run(tmp_path, config, SelectionExperiment, '--resume')
    resumed = checkpoint(tmp_path, 'resumed')
    assert resumed['metrics'] == full['metrics']
    assert resumed['best'] == full['best']
    assert resumed['settings']['checkpoint_metric'] == 'rollout_ade'
    assert resumed['settings']['checkpoint_rollout']['num_samples'] == 2


def test_resume_does_not_replace_an_earlier_better_rollout(tmp_path):
    config = config_for(tmp_path, epochs=2)
    config['training']['checkpoint_rollout']['every_epochs'] = 2
    q = np.zeros((3, 7, 1, 3), dtype=np.float32)
    q[..., 0] = .5*np.arange(7)[None, :, None]
    np.savez(tmp_path/'validation.npz', q=q)
    run(tmp_path, config)
    previous = checkpoint(tmp_path, 'run')

    config['training'] = {'epochs': 5}
    run(tmp_path, config, SelectionExperiment, '--resume')
    last = checkpoint(tmp_path, 'run', 'last')
    assert previous['completed_epochs'] == checkpoint(tmp_path, 'run')['completed_epochs'] == 2
    assert last['best'] == previous['best']
    lines = (tmp_path/'run'/'loss.log').read_text().splitlines()
    assert [line.split('epoch=')[1].split('/')[0] for line in lines if ' | ema_rollout_ade=' in line] == ['2', '4']


def test_nonfinite_rollout_waits_for_valid_score(tmp_path):
    config = config_for(tmp_path, epochs=1)
    run(tmp_path, config, UnstableExperiment)
    assert not (tmp_path/'run'/'best.pt').exists()
    assert checkpoint(tmp_path, 'run', 'last')['completed_epochs'] == 1
    assert 'rollout_validation=failed' in (tmp_path/'run'/'loss.log').read_text()

    config['training']['epochs'] = 2
    run(tmp_path, config, UnstableExperiment, '--resume')
    assert checkpoint(tmp_path, 'run')['completed_epochs'] == 2


def distributed_worker(rank, root):
    path = Path(root)
    torch.set_num_threads(1)
    os.environ['LOCAL_RANK'] = str(rank)
    dist.init_process_group('gloo', init_method=f'file://{path}/rendezvous', rank=rank, world_size=2,
                            timeout=timedelta(seconds=20))
    try:
        train(UnstableExperiment, ['--config', str(path/'train.yaml')], restore_recipe=restore_recipe)
    finally:
        dist.destroy_process_group()


def test_ddp_rollout_reduces_all_clips_and_rejects_one_rank_failure(tmp_path):
    config = config_for(tmp_path, epochs=2)
    config['flow']['reference_scale'] = 1e-12
    (tmp_path/'train.yaml').write_text(yaml.safe_dump(config))
    mp.spawn(distributed_worker, args=(str(tmp_path),), nprocs=2)
    best = checkpoint(tmp_path, 'run')
    assert best['completed_epochs'] == 2
    # Observed positions end at 2, 4, 6. Future displacements are [2, 4], [4, 8], [6, 12].
    velocity = best['ema_model']['velocity'].item()
    assert best['metrics']['ema_rollout_ade'] == pytest.approx(6 - 1.5*velocity, abs=1e-9)
    assert best['metrics']['ema_rollout_fde'] == pytest.approx(8 - 2*velocity, abs=1e-9)
    assert 'rollout_validation=failed' in (tmp_path/'run'/'loss.log').read_text()
