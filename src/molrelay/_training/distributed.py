"""Process lifecycle, exact global batches and rank-local checkpoint state."""

from contextlib import contextmanager, redirect_stdout, redirect_stderr
from datetime import timedelta
import os

import torch
import torch.distributed as dist
from torch.utils.data import Dataset, Sampler

from .logging import TrainingLog


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


@contextmanager
def session(device):
    owned = False
    requested = int(os.environ.get('WORLD_SIZE', '1'))
    try:
        if requested > 1 or world_size() > 1:
            if device.startswith('cuda'):
                if device != 'cuda':
                    raise ValueError('DDP uses training.device=cuda; torchrun assigns LOCAL_RANK')
                torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', str(rank()))))
            elif device != 'cpu':
                raise ValueError('distributed training requires cpu or cuda')
            if not dist.is_initialized():
                dist.init_process_group('nccl' if device == 'cuda' else 'gloo', timeout=timedelta(seconds=120))
                owned = True
        yield
    finally:
        if owned:
            dist.destroy_process_group()


class GlobalBatchSampler(Sampler):
    """Shard one shared epoch permutation; -1 denotes a zero-weight tail slot."""
    def __init__(self, size, batch_size, rank, world_size, seed):
        if batch_size < world_size or batch_size % world_size:
            raise ValueError('global batch_size must be divisible by world_size and at least world_size')
        self.size, self.batch_size, self.rank = size, batch_size, rank
        self.world_size, self.seed, self.epoch = world_size, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return (self.size+self.batch_size-1)//self.batch_size

    def __iter__(self):
        order = torch.randperm(self.size, generator=torch.Generator().manual_seed(self.seed+self.epoch)).tolist()
        for start in range(0, self.size, self.batch_size):
            yield order[start:start+self.batch_size][self.rank::self.world_size] or [-1]


class SystemBatchSampler(Sampler):
    """Draw the same window population before packing batches by system."""
    def __init__(self, dataset, batch_size, rank, world_size, seed, *, indices=None):
        if 'system_ids' not in dataset.data:
            raise ValueError('batch_by_system requires explicit system_ids in the trajectory data')
        self.systems = dataset.data['system_ids'].tolist()
        self.dataset, self.batch_size = dataset, batch_size
        self.rank, self.world_size, self.seed = rank, world_size, seed
        self.training = indices is None
        self.indices = range(len(dataset)) if self.training else indices
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.epoch = epoch
        self._batches = None

    def _local_batches(self):
        if self._batches is not None:
            return self._batches
        generator = torch.Generator().manual_seed(self.seed+self.epoch)
        indices = self.indices
        if self.training and self.dataset.training_sampling is None and self.dataset.samples_per_epoch is None:
            indices = torch.randperm(len(self.dataset), generator=generator).tolist()
        groups = {}
        for index in indices:
            window = self.dataset.select_window(index, generator)
            groups.setdefault(self.systems[window.trajectory], []).append(window)
        batches = [windows[start:start+self.batch_size]
                   for windows in groups.values() for start in range(0, len(windows), self.batch_size)]
        order = torch.randperm(len(batches), generator=generator).tolist() if self.training else range(len(batches))
        local_batches = []
        for index in order:
            batch = batches[index]
            local = [(window, True) for window in batch[self.rank::self.world_size]]
            if local:
                local_batches.append(local)
            elif self.training:
                # DDP still needs forward and backward on ranks with no real window in a tail batch.
                local_batches.append([(batch[0], False)])
        self._batches = local_batches
        return self._batches

    def __iter__(self):
        return iter(self._local_batches())

    def __len__(self):
        return len(self._local_batches())


class SystemWindows(Dataset):
    def __init__(self, dataset, *, validation=False):
        self.dataset, self.validation = dataset, validation

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        window, active = index
        batch = self.dataset.load_window(window, compact=True)
        return batch if self.validation else (batch, active)


class TrainingShard(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[max(0, index)], index >= 0


class Objective(torch.nn.Module):
    """Enter DDP.forward before invoking an adapter's specialized field methods."""
    def __init__(self, adapter):
        super().__init__()
        self.model = adapter.model
        self.adapter = adapter

    def forward(self, batch, generator):
        return self.adapter.loss(self.model, batch, generator)


def global_totals(total, count, device):
    if world_size() == 1:
        return total, count
    values = torch.tensor([total, count], dtype=torch.float64, device=device)
    dist.all_reduce(values)
    return values.tolist()


def weighted_loss(loss, weight):
    values = loss.new_tensor([float(weight), float(torch.isfinite(loss))])
    dist.all_reduce(values)
    if values[1].item() != world_size():
        raise FloatingPointError('nonfinite training loss on at least one rank')
    if values[0].item() <= 0:
        raise ValueError('global batch has no valid elements')
    return loss*(world_size()*weight/values[0])


def capture_rng(loader_rng, noise_rng, device):
    return dict(loader_rng=loader_rng.get_state(), noise_rng=noise_rng.get_state(), rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if device.startswith('cuda') else None)


def gather_rng(state):
    states = [None]*world_size()
    dist.all_gather_object(states, state)
    return states


class _SilentLog:
    def __init__(self, output):
        from pathlib import Path
        self.path = Path(output)/'loss.log'

    def status(self, *args): pass
    def event(self, *args): pass
    def configuration(self, *args): pass
    def epoch(self, *args): pass


@contextmanager
def training_log(output):
    if rank() == 0:
        with TrainingLog(output) as log:
            yield log
    else:
        with open(os.devnull, 'w') as sink, redirect_stdout(sink), redirect_stderr(sink):
            yield _SilentLog(output)


def check_output(check, output, checkpoint, dry_run=False):
    if world_size() == 1:
        return check(output, checkpoint, dry_run)
    error = [None]
    if rank() == 0:
        try:
            check(output, checkpoint, dry_run)
        except (ValueError, OSError) as exc:
            error[0] = str(exc)
    dist.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise FileExistsError(error[0])
