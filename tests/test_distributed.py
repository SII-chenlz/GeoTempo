"""Global batches and weighted DDP objectives on a two-process CPU group."""
from dataclasses import replace
import io
import os
import subprocess
import sys
import socket
from pathlib import Path
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from molrelay._training.engine import Settings, fit


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)

    def training_fields(self, x):
        return self.linear(x)


class ToyAdapter:
    data_path = 'weighted-synthetic'
    loss_component_names = ('squared_error',)

    def __init__(self, size=5, stochastic=False):
        torch.manual_seed(83)
        self.model = ToyModel().double()
        self.datasets = ([torch.tensor([i/10, .2-i/20, i+1.], dtype=torch.float64) for i in range(size)],
                         [torch.tensor([.3, .1, 2.], dtype=torch.float64)]*(3 if size == 7 else 1))
        self.stochastic = stochastic

    def recipe(self): return {'stochastic': self.stochastic}
    def inference_payload(self, settings, step): return {}

    def loss(self, model, batch, generator):
        prediction = model.training_fields(batch[:, :1])[:, 0]
        target = batch[:, 1]
        if self.stochastic:
            target = target + torch.rand(target.shape, generator=generator, dtype=target.dtype)*.1
        weights = batch[:, 2]
        loss = ((prediction-target).square()*weights).sum()/weights.sum()
        return loss, int(weights.sum()), dict(squared_error=loss.detach())


def check_real_prefix_gradient(rank, directory):
    """DDP gradients match a coordinate-weighted serial replay of both ranks."""
    from copy import deepcopy
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import default_collate
    from molrelay._training.distributed import Objective, weighted_loss
    from molrelay.experiment import Experiment

    data = Path(directory)/'prefixes.pt'
    if rank == 0:
        torch.save(dict(q=torch.randn(3, 9, 3, 3)*.2, times=torch.arange(9.).expand(3, -1),
                        atomic_numbers=torch.tensor([8, 1, 1]), masses=torch.tensor([16., 1., 1.]),
                        mask=torch.ones(3, dtype=torch.bool), splits=torch.arange(3), group_ids=torch.arange(3),
                        metadata=dict(representation='cartesian_positions',
                                      units=dict(length='angstrom', time='ps', mass='u'))), data)
    dist.barrier()
    adapter = Experiment(str(data), Settings(device='cpu', dtype='float64'), dict(
        network=dict(width=8, heads=2, radial_basis=4, condition_layers=1, flow_layers=1),
        generation=dict(history_frames=3), flow=dict(local_distance_weight=.5, local_distance_min_time=0.)))
    adapter.model.double()
    objective = DistributedDataParallel(Objective(adapter))
    serial = deepcopy(adapter.model)
    batches = [default_collate([adapter.datasets[0][i]]) for i in (0, 1)]
    # The second rank has a padded atom. Replay both noise streams on one model.
    batches[1]['mask'][:, -1] = False
    batches[1]['atomic_numbers'][:, -1] = 0
    seeds = [17, 29]
    loss, weight, _ = objective(batches[rank], torch.Generator().manual_seed(seeds[rank]))
    weighted_loss(loss, weight).backward()
    pieces = [adapter.loss(serial, batch, torch.Generator().manual_seed(seed))
              for batch, seed in zip(batches, seeds)]
    assert [piece[1] for piece in pieces] == [3 * 3 * 3, 3 * 2 * 3]
    assert all(piece[2]["local_distance_loss"] > 0 for piece in pieces)
    sum(loss * count for loss, count, _ in pieces).div(sum(piece[1] for piece in pieces)).backward()
    for actual, expected in zip(adapter.model.parameters(), serial.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad, atol=1e-11, rtol=1e-10)

    from molrelay._training.engine import evaluate
    with patch.object(adapter, 'loss', wraps=adapter.loss) as observed:
        raw = evaluate(adapter.model, [batches[rank]], adapter, adapter.settings)
        replay = evaluate(serial, [batches[rank]], adapter, adapter.settings)
    assert raw == replay
    seeds = [call.args[2].initial_seed() for call in observed.call_args_list]
    assert seeds[0] == seeds[1]
    by_rank = [None, None]
    dist.all_gather_object(by_rank, seeds[0])
    assert len(set(by_rank)) == 2


def distributed_worker(rank, directory, size):
    torch.set_num_threads(1)
    os.environ['LOCAL_RANK'] = str(rank)
    dist.init_process_group('gloo', init_method=f'file://{directory}/rendezvous', rank=rank, world_size=2)
    try:
        if size == 5:
            check_real_prefix_gradient(rank, directory)
        cfg = Settings(epochs=3, batch_size=4, dtype='float64', scheduler_patience=0,
                       early_stopping_patience=10, seed=7)
        adapter = ToyAdapter(size)
        # DDP broadcasts rank0 parameters before initializing every EMA replica.
        if rank:
            with torch.no_grad(): adapter.model.linear.bias.add_(.5)
        fit(adapter, Path(directory)/'distributed', cfg)
        # Check every rank's parameters agree, without relying on saved rank0 alone.
        model = fit(ToyAdapter(size), Path(directory)/'distributed', cfg,
                    torch.load(Path(directory)/'distributed/last.pt', weights_only=True))
        torch.save(model.state_dict(), Path(directory)/f'rank-{rank}.pt')
        # Rank-local noise RNG must continue exactly after an epoch checkpoint.
        fit(ToyAdapter(size, stochastic=True), Path(directory)/'full', cfg)
        fit(ToyAdapter(size, stochastic=True), Path(directory)/'resume', replace(cfg, epochs=1))
        state = torch.load(Path(directory)/'resume/last.pt', weights_only=True)
        fit(ToyAdapter(size, stochastic=True), Path(directory)/'resume', cfg, state)
        fit(ToyAdapter(size), Path(directory)/'stopped',
            replace(cfg, epochs=5, early_stopping_patience=1, early_stopping_min_delta=1.))
    finally:
        dist.destroy_process_group()


class ReferenceBatches:
    """Single-process oracle uses identical global batches, independent of sharding."""
    def __init__(self, size):
        self.size, self.epoch = size, 0

    def __len__(self): return (self.size+3)//4

    def __iter__(self):
        order = torch.randperm(self.size, generator=torch.Generator().manual_seed(8+self.epoch)).tolist()
        self.epoch += 1
        return iter([order[start:start+4] for start in range(0, self.size, 4)])


class DistributedTests(unittest.TestCase):
    def test_resume_adapter_without_network_recipe(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            output = Path(directory)/'run'
            settings = Settings(epochs=1, batch_size=4, dtype='float64')
            fit(ToyAdapter(), output, settings)
            checkpoint = torch.load(output/'last.pt', weights_only=True)
            checkpoint['settings'].pop('validation_fraction', None)
            checkpoint['settings'].pop('validation_every_epochs', None)
            checkpoint['settings'].pop('checkpoint_metric', None)
            checkpoint['settings'].pop('checkpoint_rollout', None)
            fit(ToyAdapter(), output, replace(settings, epochs=2), checkpoint)
            resumed = torch.load(output/'last.pt', weights_only=True)
            self.assertEqual(resumed['completed_epochs'], 2)
            self.assertEqual(resumed['recipe'], {'stochastic': False})

    def test_sparse_validation_schedule_replays_across_resume(self):
        cfg = Settings(epochs=7, batch_size=4, dtype='float64', seed=7, validation_fraction=.1,
                       validation_every_epochs=5, scheduler_patience=0,
                       early_stopping_patience=2, early_stopping_min_delta=1.)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            fit(ToyAdapter(7, stochastic=True), root/'full', cfg)
            fit(ToyAdapter(7, stochastic=True), root/'resumed', replace(cfg, epochs=3))
            checkpoint = torch.load(root/'resumed/last.pt', weights_only=True)
            with self.assertRaisesRegex(ValueError, 'validation_every_epochs'):
                fit(ToyAdapter(7, stochastic=True), root/'resumed', replace(cfg, validation_every_epochs=1),
                    checkpoint, dry_run=True)
            fit(ToyAdapter(7, stochastic=True), root/'resumed', cfg, checkpoint)

            full = torch.load(root/'full/last.pt', weights_only=True)
            resumed = torch.load(root/'resumed/last.pt', weights_only=True)
            self.assertEqual(full['completed_epochs'], 7)
            self.assertEqual(full['scheduler']['last_epoch'], 2)
            self.assertEqual(full['early_stopping']['bad_epochs'], 1)
            self.assertEqual(full['metrics'], resumed['metrics'])
            self.assertEqual(full['scheduler'], resumed['scheduler'])
            self.assertEqual(full['early_stopping'], resumed['early_stopping'])
            for name, value in full['ema_model'].items():
                torch.testing.assert_close(value, resumed['ema_model'][name], atol=0, rtol=0)
            self.assertNotIn('validation', full['metrics'])
            lines = (root/'resumed/loss.log').read_text().splitlines()
            epoch_lines = [line for line in lines if '[EPOCH]' in line]
            self.assertEqual(len(epoch_lines), 7)
            self.assertEqual([i for i, line in enumerate(epoch_lines, 1) if ' | val_loss=' in line], [1, 5])

    def test_global_batches_cover_every_sample_once_and_keep_empty_tail_ranks(self):
        from molrelay._training.distributed import GlobalBatchSampler
        for size in (1, 5, 7, 8):
            samplers = [GlobalBatchSampler(size, 4, rank, 2, seed=9) for rank in range(2)]
            shards = [list(sampler) for sampler in samplers]
            self.assertEqual(len(shards[0]), len(shards[1]))
            seen = [i for rank in shards for batch in rank for i in batch if i >= 0]
            self.assertEqual(sorted(seen), list(range(size)))
            for left, right in zip(*shards):
                self.assertLessEqual(sum(i >= 0 for i in left+right), 4)
            self.assertEqual(shards, [list(sampler) for sampler in samplers])
        with self.assertRaisesRegex(ValueError, 'divis'):
            GlobalBatchSampler(5, 3, 0, 2, seed=9)

    def test_two_process_weighted_updates_ema_and_resume(self):
        for size in (5, 7):
            with self.subTest(size=size), tempfile.TemporaryDirectory() as directory:
                processes = mp.spawn(distributed_worker, args=(directory, size), nprocs=2, join=False)
                deadline = time.monotonic()+60
                try:
                    while not processes.join(timeout=1):
                        if time.monotonic() > deadline:
                            self.fail('two-process regression exceeded its timeout')
                finally:
                    for process in processes.processes:
                        if process.is_alive(): process.terminate()
                    for process in processes.processes: process.join(timeout=5)
                cfg = Settings(epochs=3, batch_size=4, dtype='float64', scheduler_patience=0,
                               early_stopping_patience=10, seed=7)
                from molrelay._training import engine
                original_loader = torch.utils.data.DataLoader
                def reference_loader(dataset, **kwargs):
                    if kwargs.pop('shuffle', False):
                        kwargs.pop('batch_size')
                        kwargs['batch_sampler'] = ReferenceBatches(len(dataset))
                    return original_loader(dataset, **kwargs)
                with patch.object(engine, 'DataLoader', side_effect=reference_loader), redirect_stdout(io.StringIO()):
                    fit(ToyAdapter(size), Path(directory)/'single', cfg)
                single = torch.load(Path(directory)/'single/last.pt', weights_only=True)
                parallel = torch.load(Path(directory)/'distributed/last.pt', weights_only=True)
                for part in ('model', 'ema_model'):
                    for name, value in single[part].items():
                        self.assertFalse(name.startswith('module.'))
                        torch.testing.assert_close(parallel[part][name], value, atol=1e-12, rtol=1e-12)
                for rank in range(2):
                    state = torch.load(Path(directory)/f'rank-{rank}.pt', weights_only=True)
                    for name, value in parallel['model'].items():
                        torch.testing.assert_close(state[name], value, atol=0, rtol=0)
                actual, expected = parallel['metrics'], single['metrics']
                for metric in ('train_loss', 'validation', 'ema_validation'):
                    self.assertAlmostEqual(actual[metric], expected[metric], places=12)
                for stage, metric in (('train', 'train_loss'), ('validation', 'validation'), ('ema_validation', 'ema_validation')):
                    self.assertAlmostEqual(actual[stage+'_components']['squared_error'], expected[metric], places=12)
                log = (Path(directory)/'distributed/loss.log').read_text()
                self.assertEqual(sum('[EPOCH]' in line for line in log.splitlines()), 3)
                self.assertFalse((Path(directory)/'distributed/metrics.jsonl').exists())
                self.assertEqual(parallel['global_step'], 6)
                self.assertEqual(parallel['distributed']['world_size'], 2)
                self.assertEqual(len(parallel['distributed']['rank_states']), 2)
                stopped = torch.load(Path(directory)/'stopped/last.pt', weights_only=True)
                self.assertEqual(stopped['completed_epochs'], 2)
                self.assertTrue(stopped['metrics']['stopped_early'])
                with self.assertRaisesRegex(ValueError, 'same world_size'):
                    fit(ToyAdapter(size), Path(directory)/'distributed', cfg, parallel, dry_run=True)
                full = torch.load(Path(directory)/'full/last.pt', weights_only=True)
                resumed = torch.load(Path(directory)/'resume/last.pt', weights_only=True)
                self.assertEqual(full['metrics'], resumed['metrics'])
                self.assertEqual(full['early_stopping'], resumed['early_stopping'])
                self.assertEqual(full['scheduler'], resumed['scheduler'])
                for part in ('model', 'ema_model'):
                    for name, value in full[part].items():
                        torch.testing.assert_close(resumed[part][name], value, atol=0, rtol=0)
                for original, restored in zip(full['distributed']['rank_states'], resumed['distributed']['rank_states']):
                    for key in ('rng', 'noise_rng', 'loader_rng'):
                        torch.testing.assert_close(original[key], restored[key], atol=0, rtol=0)

    def test_torchrun_entrypoint_dry_run_atomic_training_and_resume(self):
        import yaml
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            torch.save(dict(q=torch.randn(3, 12, 2, 3)*.1, times=torch.arange(12.).expand(3, -1),
                            atomic_numbers=torch.tensor([1, 8]), masses=torch.tensor([1., 16.]),
                            mask=torch.ones(2, dtype=torch.bool), group_ids=torch.arange(3), splits=torch.arange(3),
                            metadata=dict(representation='cartesian_positions', units=dict(length='angstrom', time='ps', mass='u'))),
                       root/'data.pt')
            config = dict(data=str(root/'data.pt'), output=str(root/'run'),
                          network=dict(width=16, condition_layers=1, flow_layers=1, heads=4, radial_basis=4),
                          generation=dict(history_frames=3),
                          flow=dict(local_distance_weight=.5),
                          training=dict(device='cpu', epochs=1, batch_size=4, validation_fraction=.1))
            path = root/'train.yaml'; path.write_text(yaml.safe_dump(config))
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                port = sock.getsockname()[1]
            command = [sys.executable, '-B', '-m', 'torch.distributed.run', '--nnodes=1', '--nproc_per_node=2',
                       '--master-addr=127.0.0.1', f'--master-port={port}', '--local-addr=127.0.0.1',
                       str(Path(__file__).resolve().parents[1]/'train.py'), '--config', str(path)]
            def run(*extra, success=True):
                env = dict(os.environ)
                if sys.platform == 'darwin': env['USE_LIBUV'] = '0'
                result = subprocess.run(command+list(extra), text=True, capture_output=True, timeout=60, env=env)
                self.assertEqual(result.returncode == 0, success, result.stderr+result.stdout)
                return result
            dry = run('--dry-run')
            self.assertEqual(dry.stdout.count('"training_started": false'), 1)
            self.assertIn('"validation_windows": 1,', dry.stdout)
            self.assertFalse((root/'run').exists())
            config['training']['batch_size'] = 3; path.write_text(yaml.safe_dump(config))
            self.assertIn('divisible', run('--dry-run', success=False).stderr)
            self.assertFalse((root/'run').exists())
            config['training']['batch_size'] = 4; path.write_text(yaml.safe_dump(config))
            run()
            config['training']['epochs'] = 2; path.write_text(yaml.safe_dump(config))
            resumed = run('--resume')
            self.assertEqual(resumed.stdout.count('[EPOCH]'), 1)
            state = torch.load(root/'run/last.pt', weights_only=True)
            # Twelve frames give nine four-frame windows and three global batches per epoch.
            self.assertEqual((state['completed_epochs'], state['global_step']), (2, 6))
            self.assertEqual(state['settings']['batch_size'], 4)
            log = (root/'run/loss.log').read_text()
            self.assertEqual(sum('[EPOCH]' in line for line in log.splitlines()), 2)
            self.assertFalse((root/'run/metrics.jsonl').exists())
            self.assertAlmostEqual(state['metrics']['ema_validation'], state['metrics']['ema_validation_components']['fm_loss'])
            self.assertIn('per_rank_batch_size=2', log)
