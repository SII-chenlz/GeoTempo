from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader

from molrelay._training import distributed
from molrelay._training.engine import Settings, fit
from molrelay.atomic_data import AtomicTrajectories, RollingAtomicWindows
from molrelay.experiment import Experiment


def mixed_trajectories():
    masks = torch.tensor([[1, 0, 1, 0], [1, 1, 1, 1]] * 2, dtype=torch.bool)
    values = dict(
        q=torch.randn(4, 7, 4, 3, generator=torch.Generator().manual_seed(13)) * .2,
        times=torch.arange(7.).expand(4, -1),
        frame_lengths=torch.tensor([3, 7, 3, 3]),
        atomic_numbers=masks.long(), masses=masks.float(), mask=masks,
        splits=torch.tensor([0, 0, 1, 1]), group_ids=torch.arange(4),
        system_ids=torch.tensor([7, 9, 7, 9]),
        metadata=dict(representation='cartesian_positions',
                      units=dict(length='angstrom', time='ps', mass='u')),
    )
    return AtomicTrajectories(values)


def test_batches_have_one_system_and_keep_all_windows():
    dataset = RollingAtomicWindows(mixed_trajectories(), 3)
    sampler = distributed.SystemBatchSampler(dataset, batch_size=4, rank=0, world_size=1, seed=17)
    selections = [key for batch in sampler for key in batch]
    assert sorted(key.start for key, active in selections if key.trajectory == 1 and active) == list(range(5))
    assert [key.start for key, active in selections if key.trajectory == 0 and active] == [0]
    for batch in sampler:
        assert len({key.trajectory for key, active in batch}) == 1
    loader = DataLoader(distributed.SystemWindows(dataset), batch_sampler=sampler)
    assert sorted((len(batch['q']), batch['q'].shape[2]) for batch, _ in loader) == [(1, 2), (1, 4), (4, 4)]
    for keys, (batch, active) in zip(sampler, loader):
        assert active.all() and batch['mask'].all()
        for i, (key, _) in enumerate(keys):
            source = dataset.data['q'][key.trajectory, key.start:key.start+3]
            torch.testing.assert_close(batch['q'][i], source[:, dataset.data['mask'][key.trajectory]])
    first_epoch = [[key.start for key, _ in batch] for batch in sampler if len(batch) == 4]
    sampler.set_epoch(1)
    second_epoch = [[key.start for key, _ in batch] for batch in sampler if len(batch) == 4]
    assert first_epoch != second_epoch


def test_grouping_preserves_random_window_draws_and_validation_indices():
    dataset = RollingAtomicWindows(mixed_trajectories(), 3, lag_range=[1, 2], samples_per_epoch=33)
    sampler = distributed.SystemBatchSampler(dataset, batch_size=4, rank=0, world_size=1, seed=17)
    for epoch in (0, 1):
        sampler.set_epoch(epoch)
        keys = [key for batch in sampler for key, active in batch if active]
        torch.manual_seed(17 + epoch)
        expected = [dataset[i] for i in range(len(dataset))]
        actual = [dataset.load_window(key) for key in keys]
        def tag(item):
            return (*item['q'].flatten().tolist(), float(item['h']))
        assert sorted(map(tag, actual)) == sorted(map(tag, expected))
    validation = RollingAtomicWindows(mixed_trajectories(), 3, split=1, lag_range=[1, 2])
    for rank in range(4):
        val = distributed.SystemBatchSampler(validation, 4, rank, 4, seed=17, indices=[1])
        batches = list(DataLoader(distributed.SystemWindows(validation, validation=True), batch_sampler=val))
        if rank == 0:
            assert len(batches) == 1
            torch.testing.assert_close(batches[0]['q'][0], validation[1]['q'])
        else:
            assert not batches


def test_grouping_requires_explicit_system_ids():
    assert Settings.from_checkpoint({}).batch_by_system is False
    trajectories = mixed_trajectories()
    del trajectories.values['system_ids']
    windows = RollingAtomicWindows(trajectories, 3)
    with pytest.raises(ValueError, match='system_ids'):
        distributed.SystemBatchSampler(windows, 4, 0, 1, seed=17)


def grouped_worker(rank, directory):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'file://{directory}/rendezvous', rank=rank, world_size=4)
    try:
        root = Path(directory)
        source = str(root/'data.pt')
        settings = Settings(epochs=2, batch_size=4, batch_by_system=True, seed=13)
        recipe = dict(network=dict(width=8, heads=2, radial_basis=4, condition_layers=1, flow_layers=1),
                      generation=dict(history_frames=2))
        def run(folder, config, checkpoint=None):
            torch.manual_seed(config.seed)
            fit(Experiment(source, config, recipe), root/folder, config, checkpoint)

        run('continuous', settings)
        run('restart', replace(settings, epochs=1))
        state = torch.load(root/'restart/last.pt', weights_only=True)
        run('restart', settings, state)
    finally:
        dist.destroy_process_group()


def test_grouped_four_ranks_tail_and_resume(tmp_path):
    mixed_trajectories().save(tmp_path/'data.pt')
    mp.spawn(grouped_worker, args=(str(tmp_path),), nprocs=4, join=True)
    continuous, restarted = (torch.load(tmp_path/folder/'last.pt', weights_only=True)
                             for folder in ('continuous', 'restart'))
    assert continuous['global_step'] == restarted['global_step'] == 6
    assert continuous['metrics'] == restarted['metrics']
    for kind in ('model', 'ema_model'):
        for name, tensor in continuous[kind].items():
            torch.testing.assert_close(tensor, restarted[kind][name], atol=0, rtol=0)
