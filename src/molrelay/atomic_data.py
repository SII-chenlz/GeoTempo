"""Ordered all-atom coordinate trajectories with explicit split and unit metadata."""

import math
from bisect import bisect_left
from typing import NamedTuple
import torch
from torch.utils.data import Dataset
from pathlib import Path

from .geometric_data import geometric_values
from .periodic import periodic_geometry


class AtomicTrajectories:
    def __init__(self, values, *, allow_single_frame=False):
        required = {"q", "times", "atomic_numbers", "masses", "mask", "group_ids", "splits", "metadata"}
        if required-values.keys():
            raise ValueError(f"missing atomic fields: {sorted(required-values.keys())}")
        self.values = dict(values)
        minimum_frames = 1 if allow_single_frame else 2
        q = values["q"]
        if q.ndim != 4 or q.shape[-1] != 3 or min(q.shape[:3]) < 1 or q.shape[1] < minimum_frames or q.dtype not in (torch.float32, torch.float64):
            raise ValueError(f"q must be float32/64 [trajectories,frames>={minimum_frames},atoms,3]")
        m, f, n = q.shape[:3]
        lengths = values.get("frame_lengths", torch.full((m,), f, dtype=torch.long))
        if lengths.shape != (m,) or lengths.dtype != torch.long or ((lengths < minimum_frames) | (lengths > f)).any():
            raise ValueError("frame_lengths must contain valid integer trajectory lengths")
        if "frame_lengths" in values:
            self.values["frame_lengths"] = lengths
        for key in ("atomic_numbers", "masses", "mask"):
            value = values[key]
            if value.shape not in ((n,), (m, n)):
                raise ValueError(f"{key} must be [N] or [M,N]")
            self.values[key] = value.expand(m, n)
        z, mass, mask = (self.values[key] for key in ("atomic_numbers", "masses", "mask"))
        times, groups, splits = (values[key] for key in ("times", "group_ids", "splits"))
        if times.shape != (m, f) or groups.shape != (m,) or splits.shape != (m,):
            raise ValueError("invalid physical time, source group, or split shapes")
        if any(x.dtype != torch.long for x in (z, groups, splits)) or mask.dtype != torch.bool or not mask.any(-1).all():
            raise ValueError("integer identities/splits and a nonempty boolean atom mask are required")
        if 'system_ids' in values:
            systems = values['system_ids']
            if systems.shape != (m,) or systems.dtype != torch.long or (systems < 0).any():
                raise ValueError('system_ids must contain one nonnegative integer identity per trajectory')
        if not mass.is_floating_point() or not times.is_floating_point() or not all(torch.isfinite(x).all() for x in (q, mass, times)):
            raise ValueError("coordinates, masses and times must be finite floating-point tensors")
        if ((z[mask] < 1) | (z[mask] > 118)).any() or (mass[mask] <= 0).any() or (z[~mask] != 0).any():
            raise ValueError("valid atoms require Z=1..118 and positive mass; padded atoms require Z=0")
        if ((splits < 0) | (splits > 2)).any():
            raise ValueError("split IDs are 0=train, 1=validation, 2=test")
        for group in groups.unique():
            if splits[groups == group].unique().numel() != 1:
                raise ValueError("a source group cannot cross dataset splits")
        delta = times[:, 1:]-times[:, :-1]
        if (delta <= 0).any() or not torch.allclose(delta, delta[:, :1].expand_as(delta), atol=1e-9, rtol=1e-5):
            raise ValueError("physical times must be increasing and uniformly sampled per trajectory")
        metadata = values["metadata"]
        units = metadata.get("units", {})
        if metadata.get("representation") == "geometric_positions":
            dim = metadata.get("coordinate_dim")
            if dim not in (2, 3) or units.get("time") != "step":
                raise ValueError("geometric positions require coordinate_dim 2 or 3 and step time")
            if dim == 2 and q[..., 2].any():
                raise ValueError("planar coordinates must have z=0")
            if "cell" in values or "pbc" in values or metadata.get("periodic"):
                raise ValueError("geometric positions do not use a periodic cell")
        elif metadata.get("representation") != "cartesian_positions" or units.get("length") != "angstrom" or units.get("mass") != "u" or units.get("time") not in ("fs", "ps", "ns"):
            raise ValueError("declare cartesian_positions, angstrom, u, and a physical fs/ps/ns time unit")
        if metadata.get("periodic", False):
            if metadata.get("unwrapped") is not True or "cell" not in values:
                raise ValueError("periodic paths require explicitly unwrapped coordinates and a fixed cell")
        if "pbc" in values and "cell" not in values:
            raise ValueError("periodic flags require a cell")
        if "cell" in values:
            cell = values["cell"].expand(m, 3, 3)
            pbc = values.get("pbc", torch.ones(m, 3, dtype=torch.bool)).expand(m, 3)
            if pbc.any() and metadata.get("periodic") is not True:
                raise ValueError("periodic axis flags require periodic=true metadata")
            for i in range(m):
                periodic_geometry(cell[i], pbc[i], q[i, 0])
            self.values.update(cell=cell, pbc=pbc)

    def validate_system_batches(self):
        if 'system_ids' not in self.values:
            raise ValueError('batch_by_system requires explicit system_ids in the trajectory data')
        sizes = {}
        for system, count in zip(self.values['system_ids'].tolist(), self.values['mask'].sum(1).tolist()):
            if sizes.setdefault(system, count) != count:
                raise ValueError(f'batch_by_system requires a single atom count for system_id {system}')

    @classmethod
    def load(cls, path):
        if isinstance(path, dict):
            from ._training.configuration import data_source
            source = data_source(path)
            if source["format"] == "tensor":
                return cls.load(source["path"])
            if source["format"] == "geometric_npz":
                entries = [(split, file) for split, name in enumerate(("train", "validation", "test"))
                           for file in source["files"][name]]
                return cls(geometric_values(entries))
            if source["format"] == "npz_trajectories":
                return cls.from_npz(source)
            return cls.from_xtc(source)
        if Path(path).is_dir():
            raise ValueError("raw trajectory directories require explicit data format, topology and split file lists")
        return cls(torch.load(path, map_location="cpu", weights_only=True))

    @classmethod
    def from_npz(cls, source):
        """Read explicitly split position arrays without exposing storage padding."""
        import numpy as np
        from ._training.configuration import data_source
        source = data_source(source, inference=isinstance(source.get('files'), list))
        files = source['files']
        entries = ([(0, path) for path in files] if isinstance(files, list) else
                   [(split, path) for split, name in enumerate(('train', 'validation', 'test')) for path in files[name]])
        arrays, system_ids = [], []
        for split, path in entries:
            with np.load(path, allow_pickle=False) as values:
                q = torch.from_numpy(values['q'].copy())
                t = torch.from_numpy(values['times'].copy()).double()
                z = torch.from_numpy(values['atomic_numbers'].copy()).long()
                mass = torch.from_numpy(values['masses'].copy()).float()
                system = values['system_id'] if 'system_id' in values else None
                if system is not None and (system.ndim != 0 or system.dtype.kind not in 'iu'):
                    raise ValueError('NPZ system_id must be a scalar integer')
                system_ids.append(None if system is None else int(system))
            if q.ndim != 3 or q.shape != (len(t), len(z), 3) or len(t) < 2 or not q.is_floating_point():
                raise ValueError('invalid ordered coordinate array')
            delta = t[1:]-t[:-1]
            if not torch.isfinite(t).all() or (delta <= 0).any() or not torch.allclose(delta, delta[:1].expand_as(delta)):
                raise ValueError('NPZ physical times must increase uniformly')
            if source.get('frame_interval') is not None and not torch.allclose(delta, delta.new_tensor(source['frame_interval'])):
                raise ValueError('declared frame interval differs from NPZ timestamps')
            if arrays and (not torch.equal(z, arrays[0][3]) or not torch.equal(mass, arrays[0][4])):
                raise ValueError('atom identity or mass differs across coordinate files')
            centering = source['metadata'].get('centering', 'none')
            if centering not in ('none', 'geometric_per_frame'):
                raise ValueError('unsupported centering convention')
            if centering == 'geometric_per_frame':
                q = q-q.mean(-2, keepdim=True)
            arrays.append((split, q, t, z, mass))
        frames = max(len(a[1]) for a in arrays)
        q = torch.stack([torch.cat((a[1], a[1][-1:].expand(frames-len(a[1]), -1, -1))) for a in arrays])
        times = torch.stack([torch.cat((a[2], a[2][-1]+torch.arange(1, frames-len(a[2])+1, dtype=torch.float64)*(a[2][1]-a[2][0]))) for a in arrays])
        metadata = dict(source['metadata'], source_format='npz_trajectories', source_files=[p for _, p in entries],
                        padding='storage only; invalid beyond frame_lengths')
        values = dict(q=q, times=times, frame_lengths=torch.tensor([len(a[1]) for a in arrays]),
                      atomic_numbers=arrays[0][3], masses=arrays[0][4], mask=torch.ones(len(arrays[0][3]), dtype=torch.bool),
                      group_ids=torch.arange(len(arrays)), splits=torch.tensor([a[0] for a in arrays]), metadata=metadata)
        if any(system is not None for system in system_ids):
            if any(system is None for system in system_ids):
                raise ValueError('all NPZ trajectories must declare system_id when any one does')
            values['system_ids'] = torch.tensor(system_ids, dtype=torch.long)
        return cls(values)

    @classmethod
    def from_xtc(cls, path):
        """Read aligned solute coordinates; each source trajectory owns a split."""
        import mdtraj as md

        topology = md.load_topology(path["topology"])
        positions, times, resets, split_ids = [], [], [], []
        for split, name in enumerate(("train", "validation", "test")):
            for source in path["files"][name]:
                trajectory = md.load_xtc(source, top=topology)
                if path.get("center", True):
                    trajectory.center_coordinates()
                positions.append(torch.from_numpy(trajectory.xyz.copy())*10.)
                raw_time = torch.from_numpy(trajectory.time.copy()).double()
                resets.append(int((raw_time[1:] < raw_time[:-1]).sum()))
                interval = path.get("frame_interval")
                times.append(torch.arange(len(trajectory), dtype=torch.float64)*interval
                             if interval is not None else raw_time)
                split_ids.append(split)
        if len({tuple(q.shape) for q in positions}) != 1:
            raise ValueError("source trajectories must have matching frame and atom counts")
        atoms = list(topology.atoms)
        if any(atom.element is None for atom in atoms):
            raise ValueError("topology must identify every atomic element")
        return cls(dict(q=torch.stack(positions), times=torch.stack(times),
                        atomic_numbers=torch.tensor([atom.element.atomic_number for atom in atoms]),
                        masses=torch.tensor([atom.element.mass for atom in atoms]),
                        mask=torch.ones(len(atoms), dtype=torch.bool),
                        group_ids=torch.arange(len(positions)), splits=torch.tensor(split_ids),
                        metadata=dict(representation="cartesian_positions", source_format="xtc",
                                      units=dict(length="angstrom", time="ps", mass="u"), periodic=False,
                                      split_protocol="explicit_file_lists",
                                      centering="geometric_per_frame" if path.get("center", True) else "none", source_length_unit="nm",
                                      timestamp_resets=resets,
                                      time_source="declared_frame_interval" if path.get("frame_interval") is not None else "xtc_timestamps")))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.values, path)


def prepare_atomic(source, destination, time_unit="ps"):
    values = torch.load(source, map_location="cpu", weights_only=True)
    metadata = dict(values["metadata"])
    units = dict(metadata["units"])
    time_scales = {"fs": .001, "ps": 1., "ns": 1000.}
    length_scales = {"angstrom": 1., "nm": 10.}
    if units.get("length") not in length_scales or units.get("time") not in time_scales or time_unit not in time_scales:
        raise ValueError("declare angstrom/nm length and fs/ps/ns time before conversion")
    length_factor = length_scales[units["length"]]
    values["q"] = values["q"]*length_factor
    values["times"] = values["times"]*(time_scales[units["time"]]/time_scales[time_unit])
    if "cell" in values:
        values["cell"] = values["cell"]*length_factor
    metadata["source_units"] = units
    metadata["units"] = {**units, "length": "angstrom", "time": time_unit}
    values["metadata"] = metadata
    data = AtomicTrajectories(values)
    data.save(destination)
    return data


class AtomicWindow(NamedTuple):
    trajectory: int
    start: int
    stride: int


def load_atomic_window(data, length, window, *, compact=False):
    i, start, stride = window
    positions = slice(start, start+length*stride, stride)
    atoms = data['mask'][i] if compact else slice(None)
    result = dict(q=data['q'][i, positions, atoms], h=(data['times'][i, 1]-data['times'][i, 0])*stride)
    result.update({key: data[key][i, atoms] for key in ('atomic_numbers', 'masses', 'mask')})
    for key in ('cell', 'pbc'):
        if key in data:
            result[key] = data[key][i]
    return result


class RollingAtomicWindows(Dataset):
    """Sample complete trajectory windows at a single physical lag."""

    def __init__(self, trajectories, window_frames, stride=1, split=0, *, max_windows=None,
                 seed=0, lag_range=None, samples_per_epoch=None):
        if type(window_frames) is not int or window_frames < 2:
            raise ValueError("window_frames must be an integer >= 2")
        if type(stride) is not int or stride < 1:
            raise ValueError("stride must be positive")
        if samples_per_epoch is not None:
            if type(samples_per_epoch) is not int or samples_per_epoch < 1:
                raise ValueError('samples_per_epoch must be a positive integer or null')
            if split != 0:
                raise ValueError('samples_per_epoch applies only to training')
            if max_windows is not None:
                raise ValueError('samples_per_epoch cannot be combined with max_windows')
        self.samples_per_epoch = samples_per_epoch
        self.data = trajectories.values
        self.length, self.stride = window_frames, stride
        lengths = self.data.get("frame_lengths", torch.full((len(self.data["splits"]),), self.data["q"].shape[1]))
        self._lengths = tuple(lengths.tolist())
        if lag_range is not None and (not isinstance(lag_range, (list, tuple)) or len(lag_range) != 2 or
                                     any(type(x) is not int for x in lag_range) or not 1 <= lag_range[0] <= lag_range[1]):
            raise ValueError('lag_range must be two ordered positive frame counts')
        self.lag_range, self.split, self.seed = lag_range, split, seed
        self.log_lag_bounds = (math.log(lag_range[0]), math.log(lag_range[1]+1)) if lag_range else None
        selected = [i for i in range(len(lengths)) if int(self.data['splits'][i]) == split]
        largest = max((int(lengths[i]) for i in selected), default=0)
        maximum_lag = lag_range[1] if lag_range else stride
        required_lag = lag_range[0] if split != 0 and lag_range else maximum_lag
        required = (window_frames-1)*required_lag+1
        if required > largest:
            setting = f'training lag {required_lag}' if lag_range else f'stride {stride}'
            raise ValueError(f'{setting} is unsupported in split {split}: '
                             f'{window_frames}-frame windows require {required} frames; '
                             f'longest available trajectory has {largest}. Sampling settings were not changed.')
        self.training_sampling = None
        if lag_range is not None and split == 0:
            capacity = {i: (self._lengths[i]-1)//(self.length-1) for i in selected}
            systems = self.data.get('system_ids', torch.arange(len(lengths))).tolist()
            members = {}
            for i in selected:
                if capacity[i] >= lag_range[0]:
                    members.setdefault(systems[i], []).append((capacity[i], i))
            self._members = {}
            for system, trajectories in members.items():
                ordered = sorted(trajectories)
                self._members[system] = (tuple(c for c, _ in ordered), tuple(i for _, i in ordered))
            ordered_systems = sorted((limits[-1], system) for system, (limits, _) in self._members.items())
            self._system_limits = tuple(limit for limit, _ in ordered_systems)
            self._system_order = tuple(system for _, system in ordered_systems)
            draws = sum(max(0, self._lengths[i]-(self.length-1)*lag_range[1]) for i in selected)
            self.indices = range(draws)
            self.training_sampling = dict(policy='actual_lag_system_trajectory_start_v1',
                system_id_source='provided' if 'system_ids' in self.data else 'per_trajectory_fallback',
                trajectory_indices=selected, frame_lengths=[self._lengths[i] for i in selected],
                system_ids=[systems[i] for i in selected], lag_range=list(lag_range))
        else:
            self.indices = []
            for i in selected:
                upper = self._supported_upper(i) if lag_range else stride
                if lag_range and upper < lag_range[0]:
                    continue
                starts = self._lengths[i] - (window_frames-1)*upper
                self.indices.extend((i, start) for start in range(starts))
        if not self.indices:
            raise ValueError("selected split has no complete atomic trajectory windows")
        if max_windows is not None:
            if type(max_windows) is not int or max_windows < 1:
                raise ValueError("max_windows must be a positive integer or null")
            if self.training_sampling is not None:
                self.indices = range(min(max_windows, len(self.indices)))
            else:
                order = torch.randperm(len(self.indices), generator=torch.Generator().manual_seed(seed))
                self.indices = [self.indices[i] for i in order[:max_windows].tolist()]
        if self.training_sampling is not None:
            self.training_sampling['epoch_draws'] = len(self)

    def _supported_upper(self, trajectory):
        return min(self.lag_range[1], (self._lengths[trajectory]-1)//(self.length-1))

    def _draw_lag(self, upper, generator=None):
        low, high = self.log_lag_bounds
        if upper != self.lag_range[1]:
            high = math.log(upper+1)
        value = float(torch.rand((), dtype=torch.float64, generator=generator))
        return min(upper, max(self.lag_range[0], math.floor(math.exp(low+value*(high-low)))))

    def __len__(self):
        return len(self.indices) if self.samples_per_epoch is None else self.samples_per_epoch

    def __getitem__(self, index):
        return self.load_window(self.select_window(index))

    def select_window(self, index, generator=None):
        range(len(self))[index]
        stride = self.stride
        if self.training_sampling is not None:
            stride = self._draw_lag(self.lag_range[1], generator)
            first = bisect_left(self._system_limits, stride)
            system = self._system_order[first+int(torch.randint(len(self._system_order)-first, (), generator=generator))]
            limits, members = self._members[system]
            first = bisect_left(limits, stride)
            i = members[first+int(torch.randint(len(members)-first, (), generator=generator))]
            start = int(torch.randint(self._lengths[i]-(self.length-1)*stride, (), generator=generator))
        else:
            if self.samples_per_epoch is not None:
                index = int(torch.randint(len(self.indices), (), generator=generator))
            i, start = self.indices[index]
            if self.lag_range:
                if self.split != 0:
                    generator = torch.Generator().manual_seed(self.seed+100003+index)
                stride = self._draw_lag(self._supported_upper(i), generator)
        return AtomicWindow(i, start, stride)

    def load_window(self, window, *, compact=False):
        return load_atomic_window(self.data, self.length, window, compact=compact)


def load_observed_xtc(source, trajectory, start, history, stride):
    """Read the selected historical frames without loading any training splits."""
    import mdtraj as md
    import numpy as np
    from ._training.configuration import data_source
    source = data_source(source, inference=True)
    files = source['files']
    if isinstance(files, dict):
        raise ValueError("select a split before loading observed XTC files")
    if not 0 <= trajectory < len(files) or start < 0:
        raise ValueError('requested observation history is outside the atomic trajectory')
    topology = md.load_topology(source['topology'])
    interval = source.get('frame_interval')
    observed = []
    with md.open(files[trajectory]) as reader:
        for index in range(start, start+history*stride, stride):
            if index >= len(reader):
                raise ValueError('requested observation history is outside the atomic trajectory')
            reader.seek(index)
            observed.append(reader.read_as_traj(topology, n_frames=1))
        if interval is None and history == 1:
            last = len(reader)-1
            if last == 0:
                raise ValueError('one-frame XTC input requires explicit frame_interval in ps')
            neighbor = start+stride
            if neighbor > last:
                neighbor = max(0, start-stride) if start else last
            # Read a nearby timestamp to infer the interval without adding to the conditioning frames.
            reader.seek(neighbor)
            neighbor_time = float(reader.read(n_frames=1, atom_indices=[0])[1][0])
            sampled_interval = (neighbor_time-float(observed[0].time[0]))*stride/(neighbor-start)
    q = torch.from_numpy(np.concatenate([frame.xyz for frame in observed]))*10.
    if source.get('center', True):
        q = q-q.mean(-2, keepdim=True)
    if interval is None:
        times = torch.tensor([float(frame.time[0]) for frame in observed], dtype=torch.float64)
        h = times.new_tensor(sampled_interval) if history == 1 else times[1]-times[0]
        if not torch.isfinite(h) or h <= 0 or not torch.allclose(times[1:]-times[:-1], h.expand(history-1)):
            raise ValueError('observed timestamps must be increasing and uniformly sampled')
    else:
        times = torch.arange(start, start+history*stride, stride, dtype=torch.float64)*interval
        h = torch.tensor(interval*stride, dtype=torch.float64)
    atoms = list(topology.atoms)
    if any(atom.element is None for atom in atoms):
        raise ValueError('topology must identify every atomic element')
    return dict(q=q[None], h=h[None], base_time=times[-1],
                atomic_numbers=torch.tensor([[atom.element.atomic_number for atom in atoms]]),
                masses=torch.tensor([[atom.element.mass for atom in atoms]]),
                mask=torch.ones(1, len(atoms), dtype=torch.bool),
                units=dict(length='angstrom', time='ps', mass='u'))
