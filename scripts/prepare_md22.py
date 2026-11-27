"""Convert raw MD22 NPZ trajectories for joint training and per-molecule testing."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from ase.data import atomic_masses

from molrelay.atomic_data import AtomicTrajectories


SYSTEMS = {
    "Ac_Ala3_NHMe": "md22_Ac-Ala3-NHMe.npz",
    "AT_AT": "md22_AT-AT.npz",
    "AT_AT_CG_CG": "md22_AT-AT-CG-CG.npz",
    "buckyball_catcher": "md22_buckyball-catcher.npz",
    "DHA": "md22_DHA.npz",
    "double_walled_nanotube": "md22_dw_nanotube.npz",
    "stachyose": "md22_stachyose.npz",
}
CAPS = (500, 2000, 2000)
HISTORY_FRAMES = FUTURE_FRAMES = 10
RAW_STRIDE = 10
FMN_COMMIT = "b89af4d0df30e1a15b2da61c9ddcc0aeb1e9c923"
GSE_COMMIT = "00233f826dbef4a589ce7e97338ee401fa5fa40a"


def benchmark_indices(raw_frames):
    """Recreate FMN's published start order and cut clips as in GSE-Flow's MD17 reader."""
    frames = raw_frames - 1
    # The 3000-frame margin belongs to the published FMN indices only.
    candidates = np.arange(int(frames * 0.1), int(frames * 0.98 - 3000), dtype=np.int64)
    rng = np.random.RandomState(100)
    offsets = RAW_STRIDE * np.arange(HISTORY_FRAMES + FUTURE_FRAMES, dtype=np.int64)
    remaining = candidates
    result = []
    for ratio, cap in zip((0.4, 0.2, 0.2), CAPS):
        starts = rng.choice(remaining, size=int(ratio * len(candidates)), replace=False)
        remaining = np.setdiff1d(remaining, starts, assume_unique=True)
        starts = starts[:cap]
        result.append(starts[starts + offsets[-1] < frames, None] + offsets)
    return result


def read_system(path):
    with np.load(path, allow_pickle=False) as data:
        positions = data["R"]
        numbers = data["z"].reshape(-1)
    if positions.ndim != 3 or positions.shape[1:] != (len(numbers), 3):
        raise ValueError(f"{path}: expected R [frames, atoms, 3] and z [atoms]")
    if numbers.dtype.kind not in "iu" or not ((1 <= numbers) & (numbers <= 118)).all():
        raise ValueError(f"{path}: z must contain valid atomic numbers")
    heavy = np.flatnonzero(numbers > 1)
    if not len(heavy):
        raise ValueError(f"{path}: no heavy atoms")
    clips = benchmark_indices(len(positions))
    if not all(map(len, clips)):
        raise ValueError(f"{path}: insufficient frames for an MD22 split")
    species = numbers[heavy].astype(np.int64)
    counts = tuple(map(len, clips))
    frames = np.concatenate(clips)
    values = dict(
        q=torch.from_numpy(positions[frames[..., None], heavy].astype(np.float32, copy=False)),
        times=torch.from_numpy(frames).double(),
        original_frame_indices=torch.from_numpy(frames),
        atomic_numbers=torch.from_numpy(species),
        masses=torch.from_numpy(atomic_masses[species]).float(),
        mask=torch.ones(len(heavy), dtype=torch.bool),
        splits=torch.repeat_interleave(torch.arange(3), torch.tensor(counts)),
    )
    return values, counts, len(numbers)


def prepare(source, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {output}")
    for raw_file in SYSTEMS.values():
        if not (source / raw_file).is_file():
            raise FileNotFoundError(source / raw_file)

    metadata = dict(
        representation="cartesian_positions", units=dict(length="angstrom", time="fs", mass="u"),
        periodic=False, centering="none", dataset="MD22",
        split_protocol=dict(repository="https://github.com/NanzheHuang/FMN.git", commit=FMN_COMMIT,
                            clip_limits=list(CAPS), indices="recreated from published MD22 splitter"),
        sampling_protocol=dict(repository="https://github.com/aegine/GSE-Flow", commit=GSE_COMMIT,
                               adapted_from="MD17", heavy_atoms_only=True, raw_stride=RAW_STRIDE,
                               frame_interval_fs=RAW_STRIDE, observed_frames=HISTORY_FRAMES,
                               future_frames=FUTURE_FRAMES),
    )
    train_val = []
    systems = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".md22-", dir=output.parent) as temporary:
        staged = Path(temporary) / "output"
        test = staged / "test"
        test.mkdir(parents=True)
        for system_id, (name, raw_file) in enumerate(SYSTEMS.items()):
            values, counts, raw_atoms = read_system(source / raw_file)
            splits = values["splits"]
            values.update(system_ids=torch.full_like(splits, system_id), group_ids=system_id * 3 + splits)
            n_atoms = len(values["atomic_numbers"])
            systems[str(system_id)] = dict(name=name, source_file=raw_file, raw_atoms=raw_atoms,
                                           heavy_atoms=n_atoms, split_counts=list(counts))
            row_fields = {key for key in values if key not in {"atomic_numbers", "masses", "mask"}}
            boundary = counts[0] + counts[1]
            held_out = {key: value[boundary:].clone() if key in row_fields else value
                        for key, value in values.items()}
            held_out["metadata"] = dict(metadata, role="test", molecule=name, system_id=system_id)
            AtomicTrajectories(held_out)
            torch.save(held_out, test / f"{name}.pt")
            train_val.append({key: value[:boundary].clone() if key in row_fields else value
                              for key, value in values.items()})
            print(f"{name}: heavy atoms={n_atoms} | train/val/test={counts}", flush=True)

        max_atoms = max(len(values["atomic_numbers"]) for values in train_val)
        for values in train_val:
            count, _, atoms, _ = values["q"].shape
            padding = max_atoms - atoms
            values["q"] = torch.nn.functional.pad(values["q"], (0, 0, 0, padding))
            for key in ("atomic_numbers", "masses", "mask"):
                values[key] = torch.nn.functional.pad(values[key], (0, padding)).expand(count, max_atoms)
        joint = {key: torch.cat([values[key] for values in train_val]) for key in train_val[0]}
        joint["metadata"] = dict(metadata, systems=systems, role="train_validation")
        AtomicTrajectories(joint).validate_system_batches()
        torch.save(joint, staged / "all.pt")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {output}")
        staged.rename(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Directory containing the seven raw MD22 NPZ files")
    parser.add_argument("--output", required=True, type=Path, help="New directory for all.pt and test/*.pt")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    prepare(args.input, args.output)


if __name__ == "__main__":
    main()
