"""Read unit-independent coordinate clips into the shared batching layout."""

import math

import numpy as np
import torch


def _read_file(path):
    with np.load(path, allow_pickle=False) as archive:
        if 'q' not in archive:
            raise ValueError(f'{path}: geometric NPZ requires q')
        if {'cell', 'pbc'} & set(archive.files):
            raise ValueError(f'{path}: periodic coordinates require a molecular input format')
        q = archive['q']
        if q.ndim == 3:
            q = q[None]
        if q.ndim != 4 or q.shape[-1] not in (2, 3) or min(q.shape) < 1 or q.dtype.kind not in 'fiu':
            raise ValueError(f'{path}: q must be numeric [T,N,D] or [B,T,N,D], with D=2 or 3')
        clips, _, nodes, _ = q.shape
        shape = (clips, nodes)
        mask = archive['mask'] if 'mask' in archive else np.ones(shape, dtype=bool)
        if mask.dtype != np.bool_ or mask.shape not in ((nodes,), shape):
            raise ValueError(f'{path}: mask must be boolean [N] or [B,N]')
        mask = np.broadcast_to(mask, shape)
        if not mask.any(axis=1).all():
            raise ValueError(f'{path}: each clip needs at least one valid node')
        types = archive['node_types'] if 'node_types' in archive else np.zeros(shape, dtype=np.int64)
        if types.dtype.kind not in 'iu' or types.shape not in ((nodes,), shape):
            raise ValueError(f'{path}: node_types must be integer [N] or [B,N]')
        types = np.broadcast_to(types, shape)
        if (types[mask] < 0).any() or (types[mask] > 117).any():
            raise ValueError(f'{path}: valid node_types must be between 0 and 117')
        interval = archive['frame_interval'] if 'frame_interval' in archive else np.array(1.)
        if interval.ndim != 0 or interval.dtype.kind not in 'fiu' or not math.isfinite(float(interval)) or interval <= 0:
            raise ValueError(f'{path}: frame_interval must be a finite positive scalar')

    q = np.where(mask[:, None, :, None], q, 0).astype(np.float64 if q.dtype == np.float64 else np.float32)
    # The shared embedding reserves zero for padding.
    numbers = np.zeros(shape, dtype=np.int64)
    numbers[mask] = types[mask].astype(np.int64) + 1
    return torch.from_numpy(q), torch.from_numpy(numbers), torch.tensor(mask), float(interval)


def geometric_values(entries):
    """Pack explicitly ordered (split, path) entries; retain clip and node masks."""
    files = [(split, *_read_file(path)) for split, path in entries]
    dims = {q.shape[-1] for _, q, _, _, _ in files}
    if len(dims) != 1:
        raise ValueError('geometric files must use the same coordinate dimension')
    dim = dims.pop()
    count = sum(len(q) for _, q, _, _, _ in files)
    frames = max(q.shape[1] for _, q, _, _, _ in files)
    nodes = max(q.shape[2] for _, q, _, _, _ in files)
    dtype = torch.float64 if any(q.dtype == torch.float64 for _, q, _, _, _ in files) else torch.float32
    values = dict(q=torch.zeros(count, frames, nodes, 3, dtype=dtype),
                  times=torch.empty(count, frames, dtype=torch.float64),
                  atomic_numbers=torch.zeros(count, nodes, dtype=torch.long),
                  masses=torch.ones(count, nodes, dtype=dtype),
                  mask=torch.zeros(count, nodes, dtype=torch.bool),
                  group_ids=torch.empty(count, dtype=torch.long), splits=torch.empty(count, dtype=torch.long),
                  frame_lengths=torch.empty(count, dtype=torch.long),
                  frame_intervals=torch.empty(count, dtype=torch.float64),
                  metadata=dict(representation='geometric_positions', coordinate_dim=dim, units=dict(time='step')))
    start = 0
    steps = torch.arange(frames, dtype=torch.float64)
    for group, (split, q, numbers, mask, interval) in enumerate(files):
        clips, length, n, _ = q.shape
        rows = slice(start, start+clips)
        values['q'][rows, :length, :n, :dim] = q
        values['times'][rows] = steps * interval
        values['atomic_numbers'][rows, :n] = numbers
        values['mask'][rows, :n] = mask
        values['group_ids'][rows] = group
        values['splits'][rows] = split
        values['frame_lengths'][rows] = length
        values['frame_intervals'][rows] = interval
        start += clips
    return values
