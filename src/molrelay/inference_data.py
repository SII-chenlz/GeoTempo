"""Load starting conformations and optional future references."""
import numpy as np
import torch
from torch.utils.data import Dataset

from .atomic_data import AtomicTrajectories, load_observed_xtc
from .geometric_data import geometric_values


class Observations(Dataset):
    def __init__(self, source, generation, start, *, observed_frames=1, test_only=False,
                 target_frames=None, trajectory=0):
        if type(observed_frames) is not int or observed_frames < 1:
            raise ValueError('observed_frames must be a positive integer')
        self.source = source if isinstance(source, dict) else dict(format='tensor', path=source)
        self.generation, self.start = generation, start
        self.observed_frames = observed_frames
        self.target_frames = target_frames
        self.values = None
        geometric = self.source['format'] == 'geometric_npz'
        if geometric != (generation.get('representation') == 'geometric_positions'):
            raise ValueError('data format and checkpoint coordinate representation differ')
        if geometric:
            files = self.source['files']
            if test_only and isinstance(files, dict):
                files = files['test']
            elif test_only or not isinstance(files, list):
                raise ValueError('use test files for evaluation or an observed file list for generation')
            self.values = geometric_values([(0, file) for file in files])
            if self.values['metadata']['coordinate_dim'] != generation['coordinate_dim']:
                raise ValueError('data and checkpoint coordinate dimensions differ')
            self.indices = list(range(len(self.values['q'])))
            self.files = None
        elif self.source['format'] == 'tensor':
            self.values = torch.load(self.source['path'], map_location='cpu', weights_only=True)
            if not test_only:
                self.values = dict(self.values)
                q = self.values['q']
                if q.ndim in (2, 3):
                    q = q[None] if q.ndim == 3 else q[None, None]
                    self.values['q'] = q
                    if 'times' in self.values:
                        self.values['times'] = self.values['times'].reshape(1, -1)
                    elif self.source.get('frame_interval') is not None:
                        self.values['times'] = (torch.arange(q.shape[1], dtype=torch.float64)*self.source['frame_interval'])[None]
            count = len(self.values['q'])
            if test_only:
                splits = self.values.get('splits')
                if splits is None or splits.shape != (count,) or splits.dtype != torch.long:
                    raise ValueError('test evaluation requires per-trajectory splits (0=train, 1=validation, 2=test)')
                if ((splits < 0) | (splits > 2)).any():
                    raise ValueError('invalid split IDs')
                self.indices = torch.where(splits == 2)[0].tolist()
            else:
                self.indices = list(range(count))
            self.files = None
        elif self.source['format'] in ('npz_trajectories', 'xtc'):
            files = self.source['files']
            if test_only:
                if not isinstance(files, dict) or not files.get('test'):
                    raise ValueError('test evaluation requires data.files.test')
                files = files['test']
            elif not isinstance(files, list):
                raise ValueError('extrapolation requires an explicit list of observed files, not split lists')
            self.files = files
            self.source = dict(self.source, files=files)
            self.indices = list(range(len(files)))
        else:
            raise ValueError('generation supports tensor, npz_trajectories and xtc inputs')
        if not self.indices:
            raise ValueError('no test trajectories' if test_only else 'no observed trajectories')
        if not test_only:
            if not 0 <= trajectory < len(self.indices):
                raise ValueError('requested observation trajectory is outside input data')
            self.indices = [self.indices[trajectory]]

    def is_md17_benchmark(self):
        """Recognize a forecast through frame 30 with at most 10 observed frames."""
        if (self.values is None or self.start != 0 or self.generation['stride'] != 1
                or self.observed_frames > 10 or self.target_frames != 30-self.observed_frames):
            return False
        metadata = self.values['metadata']
        lengths = self.values.get('frame_lengths')
        full_clips = (self.values['q'].shape[1] == 30 if lengths is None
                      else bool((lengths[self.indices] == 30).all()))
        return metadata.get('dataset') == 'MD17' and full_clips

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        gen = self.generation
        last_observed = self.start+(self.observed_frames-1)*gen['stride']
        interval = self.source.get('frame_interval')
        if self.source['format'] == 'geometric_npz':
            interval = float(self.values['frame_intervals'][index])
        if self.source['format'] == 'xtc':
            result = load_observed_xtc(self.source, index, self.start, self.observed_frames, gen['stride'])
            result = {k: v[0] if isinstance(v, torch.Tensor) and k != 'base_time' else v
                      for k, v in result.items()}
            result['times'] = result['base_time']-result['h']*torch.arange(self.observed_frames-1, -1, -1)
        else:
            values = self.values
            row = index
            if values is None:
                with np.load(self.files[index], allow_pickle=False) as archive:
                    values = {k: torch.from_numpy(archive[k].copy()) for k in ('q', 'times', 'atomic_numbers', 'masses')}
                values['q'] = values['q'][None]
                values['times'] = values['times'][None]
                values['mask'] = torch.ones_like(values['atomic_numbers'], dtype=torch.bool)
                values['metadata'] = self.source['metadata']
                row = 0
            result = observe(values, row, self.start, self.observed_frames, gen['stride'],
                             interval)
            if self.source['format'] == 'npz_trajectories':
                centering = self.source['metadata'].get('centering', 'none')
                if centering not in ('none', 'geometric_per_frame'):
                    raise ValueError('unsupported centering convention')
                if centering == 'geometric_per_frame':
                    result['q'] = result['q']-result['q'].mean(-2, keepdim=True)
        if result['units']['time'] != gen['time_unit']:
            raise ValueError('data and checkpoint physical time units differ')
        if self.target_frames is not None:
            future_start = last_observed+gen['stride']
            if self.source['format'] == 'xtc':
                reference = load_observed_xtc(self.source, index, last_observed,
                                             self.target_frames+1, gen['stride'])
                target, base = reference['q'][0, 1:], reference['base_time']
                elapsed = base.double()-result['base_time'].double()
                if not torch.isclose(elapsed, self.target_frames*result['h'].double()):
                    raise ValueError('reference times do not follow the observation history')
            else:
                try:
                    reference = observe(values, row, future_start, self.target_frames,
                                        gen['stride'], interval)
                except ValueError as exc:
                    raise ValueError(f'trajectory {index}: missing or invalid future reference: {exc}') from exc
                target = reference['q']
                elapsed = reference['times'].double()-result['base_time'].double()
                expected = result['h'].double()*torch.arange(1, self.target_frames+1)
                if not torch.allclose(elapsed, expected):
                    raise ValueError('reference times do not follow the observation history')
                if self.source['format'] == 'npz_trajectories' and centering == 'geometric_per_frame':
                    target = target-target.mean(-2, keepdim=True)
            result['target'] = target
        result['trajectory'] = index
        result['source'] = self.files[index] if self.files else self.source['path']
        return result


def observe(values, index, start, history, stride, interval):
    """Select only history coordinates; future targets are never validated or consumed."""
    raw = values['q']
    if raw.ndim != 4 or raw.shape[-1] != 3:
        raise ValueError('q must be [trajectories, frames, atoms, 3]')
    length = int(values['frame_lengths'][index]) if 'frame_lengths' in values else raw.shape[1]
    end = start+(history-1)*stride
    if not 1 <= length <= raw.shape[1] or start < 0 or end >= length:
        raise ValueError(f'trajectory {index}: insufficient frames for count={history}, stride={stride}, start={start}')
    times = values['times'][index]
    if times.shape != (raw.shape[1],):
        raise ValueError('times must match the trajectory frames')
    if length > 1:
        dt = times[1]-times[0]
        if interval is not None and not torch.isclose(dt, dt.new_tensor(interval)):
            raise ValueError('frame_interval differs from stored timestamps')
    elif interval is None:
        raise ValueError('single-frame input requires data.frame_interval in the declared time unit')
    else:
        dt = times.new_tensor(interval)
    if not torch.isfinite(dt) or dt <= 0:
        raise ValueError('frame interval must be finite and positive')
    selection = slice(start, end+1, stride)
    selected = dict(q=raw[index:index+1, selection], times=times[None, selection],
                    metadata=values['metadata'], group_ids=torch.zeros(1, dtype=torch.long),
                    splits=torch.zeros(1, dtype=torch.long))
    for key in ('atomic_numbers', 'masses', 'mask'):
        v = values[key]
        selected[key] = v if v.ndim == 1 else v[index:index+1]
    for key, dimension in (('cell', 2), ('pbc', 1)):
        if key in values:
            v = values[key]
            selected[key] = v if v.ndim == dimension else v[index:index+1]
    checked = AtomicTrajectories(selected, allow_single_frame=True).values
    if history > 1 and not torch.allclose(checked['times'][0, 1:]-checked['times'][0, :-1],
                                         (dt*stride).expand(history-1)):
        raise ValueError('observed times do not match stride and frame interval')
    result = {key: checked[key][0] for key in ('q', 'times', 'atomic_numbers', 'masses', 'mask')}
    for key in ('cell', 'pbc'):
        if key in checked:
            result[key] = checked[key][0]
    result.update(h=dt*stride, base_time=times[end], units=checked['metadata']['units'])
    return result


def collate_observations(items):
    """Pad atoms within a batch; each item retains its own physical interval/cell."""
    count, history = len(items), items[0]['q'].shape[0]
    atoms = max(len(item['atomic_numbers']) for item in items)
    dtype = items[0]['q'].dtype
    batch = dict(q=torch.zeros(count, history, atoms, 3, dtype=dtype),
                 atomic_numbers=torch.zeros(count, atoms, dtype=torch.long),
                 masses=torch.ones(count, atoms, dtype=dtype), mask=torch.zeros(count, atoms, dtype=torch.bool))
    for i, item in enumerate(items):
        n = len(item['atomic_numbers'])
        for key in ('q', 'atomic_numbers', 'masses', 'mask'):
            if key == 'q':
                batch[key][i, :, :n] = item[key]
            else:
                batch[key][i, :n] = item[key]
    batch['h'] = torch.stack([x['h'] for x in items])
    if any('cell' in item for item in items):
        batch['cell'] = torch.stack([x.get('cell', torch.eye(3, dtype=dtype)) for x in items])
        batch['pbc'] = torch.stack([x.get('pbc', torch.zeros(3, dtype=torch.bool)) for x in items])
    batch['items'] = items
    return batch
