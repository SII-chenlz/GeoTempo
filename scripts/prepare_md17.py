"""Export complete MD17 benchmark clips from ordered coordinate caches."""

import argparse
from pathlib import Path

import numpy as np
import torch

from molrelay.atomic_data import AtomicTrajectories


SPLITS = ("train", "validation", "test")
COUNTS = (5000, 1000, 1000)
CLIP_FRAMES = 30
RAW_INTERVAL_FS = 0.5
DOWNSAMPLE = 10


def benchmark_indices(total_frames):
    """Select downsampled clips from all but the final raw frame using integer start indices."""
    grid = np.arange(0, total_frames - 1, DOWNSAMPLE, dtype=np.int64)
    boundaries = (0, int(len(grid) * .6), int(len(grid) * (.6 + .2)),
                  int(len(grid) * (.6 + .2 + .2)))
    indices, splits = [], []
    for split, (name, count) in enumerate(zip(SPLITS, COUNTS)):
        segment = grid[boundaries[split]:boundaries[split + 1]]
        legal = len(segment) - CLIP_FRAMES + 1
        if legal < count:
            raise ValueError(f"{name}: {legal} legal starts cannot supply {count} benchmark clips")
        starts = np.arange(count, dtype=np.int64) * (legal // count)
        indices.append(segment[starts[:, None] + np.arange(CLIP_FRAMES)])
        splits.append(np.full(count, split, dtype=np.int64))
    return np.concatenate(indices), np.concatenate(splits)


def load_ordered_cache(directory):
    """Reassemble the original sequence; the cache's old split is not reused."""
    coordinates, times, indices = [], [], []
    numbers = masses = None
    for split in SPLITS:
        with np.load(directory / f"{split}.npz", allow_pickle=False) as source:
            q, t, frames = (source[key].copy() for key in ("q", "times", "frame_indices"))
            z, mass = (source[key].copy() for key in ("atomic_numbers", "masses"))
        if q.shape != (len(t), len(z), 3) or frames.shape != (len(t),):
            raise ValueError(f"{directory}/{split}.npz: inconsistent coordinate/time/index shapes")
        if numbers is not None and (not np.array_equal(numbers, z) or not np.array_equal(masses, mass)):
            raise ValueError(f"{directory}: atom identities or masses differ between cache files")
        numbers, masses = z, mass
        coordinates.append(q)
        times.append(t)
        indices.append(frames)
    q, t, frames = np.concatenate(coordinates), np.concatenate(times), np.concatenate(indices)
    if frames.dtype.kind not in "iu" or not np.array_equal(frames, np.arange(len(q))):
        raise ValueError(f"{directory}: cache must contain the complete ordered raw sequence without gaps")
    if not np.array_equal(t, frames * RAW_INTERVAL_FS):
        raise ValueError(f"{directory}: expected original MD17 timestamps in fs (0.5 fs per raw frame)")
    return q, t, numbers, masses


def prepare_molecule(source, destination, molecule):
    path = destination / f"{molecule}.pt"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    q, times, numbers, masses = load_ordered_cache(source / molecule)
    frames, splits = benchmark_indices(len(q))
    values = dict(
        q=torch.from_numpy(q[frames]), times=torch.from_numpy(times[frames]),
        atomic_numbers=torch.from_numpy(numbers).long(), masses=torch.from_numpy(masses),
        mask=torch.ones(len(numbers), dtype=torch.bool),
        group_ids=torch.from_numpy(splits.copy()), splits=torch.from_numpy(splits),
        system_ids=torch.zeros(len(frames), dtype=torch.long),
        original_frame_indices=torch.from_numpy(frames),
        metadata=dict(
            representation="cartesian_positions", units=dict(length="angstrom", time="fs", mass="u"),
            periodic=False, centering="none", dataset="MD17", molecule=molecule,
            frame_interval_fs=RAW_INTERVAL_FS * DOWNSAMPLE, clip_frames=CLIP_FRAMES,
            split_ratio=[.6, .2, .2], clip_counts=dict(zip(SPLITS, COUNTS)),
            benchmark=dict(observed_frames=10, predicted_frames=20),
            source_loader="https://github.com/hanjq17/GeoTDM/blob/main/datasets/md17.py"))
    data = AtomicTrajectories(values)
    destination.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    with temporary.open("xb") as handle:
        torch.save(data.values, handle)
    try:
        saved = AtomicTrajectories.load(temporary).values
        for key in ("q", "times", "atomic_numbers", "masses", "original_frame_indices", "splits"):
            if not torch.equal(saved[key], data.values[key]):
                raise ValueError(f"{molecule}: {key} differs after saving")
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
        temporary.rename(path)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(molecule=molecule, raw_frames=len(q), shape=list(values["q"].shape), output=str(path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Root containing molecule/{train,validation,test}.npz")
    parser.add_argument("--output", required=True, type=Path, help="New directory for complete 30-frame clips")
    parser.add_argument("--molecules", nargs="+", help="Default: all molecules with an ordered NPZ cache")
    args = parser.parse_args(argv)
    names = args.molecules or sorted(p.name for p in args.input.iterdir()
                                    if p.is_dir() and all((p / f"{s}.npz").is_file() for s in SPLITS))
    if not names:
        parser.error("no ordered MD17 caches found")
    for name in names:
        if (args.output / f"{name}.pt").exists():
            raise FileExistsError(f"Refusing to overwrite {args.output / f'{name}.pt'}")
    torch.set_num_threads(1)
    for name in names:
        result = prepare_molecule(args.input, args.output, name)
        print(f"{name}: shape={result['shape']} | train=5000 val=1000 test=1000 | dt=5 fs | {result['output']}", flush=True)


if __name__ == "__main__":
    main()
