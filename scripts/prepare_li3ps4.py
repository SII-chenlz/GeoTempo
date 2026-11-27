"""Convert the Dryad Li3PS4 XYZ to fixed-cell training trajectories."""

import argparse
from collections import Counter
from itertools import islice
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from ase.data import atomic_masses, atomic_numbers
import numpy as np
import torch

from molrelay.atomic_data import AtomicTrajectories


CELL_LENGTHS = (12.78, 15.74, 12.04)  # Angstrom, from the Dryad README.
COMPOSITION = {"Li": 48, "P": 16, "S": 64}
ATOM_COUNT = sum(COMPOSITION.values())


def read_xyz(path):
    frames = []
    symbols = None
    with path.open() as stream:
        for header in stream:
            frame = len(frames)
            if header.strip() != str(ATOM_COUNT) or stream.readline() == "":
                raise ValueError(f"{path}: invalid XYZ header at frame {frame}")
            rows = [line.split() for line in islice(stream, ATOM_COUNT)]
            if len(rows) != ATOM_COUNT or any(len(row) != 4 for row in rows):
                raise ValueError(f"{path}: invalid atom rows at frame {frame}")
            current_symbols = tuple(row[0] for row in rows)
            if symbols is None:
                if Counter(current_symbols) != COMPOSITION:
                    raise ValueError(f"{path}: expected 48 Li, 16 P and 64 S atoms")
                symbols = current_symbols
            elif current_symbols != symbols:
                raise ValueError(f"{path}: atom order differs at frame {frame}")
            coordinates = np.array([row[1:] for row in rows], dtype=np.float64)
            if not np.isfinite(coordinates).all():
                raise ValueError(f"{path}: nonfinite coordinates at frame {frame}")
            frames.append(coordinates)
    if not frames:
        raise ValueError(f"{path}: no XYZ frames")
    return frames, symbols


def prepare(source, output, train_end, validation_end, cell_lengths):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    cell = np.asarray(cell_lengths, dtype=np.float64)
    if cell.shape != (3,) or not np.isfinite(cell).all() or (cell <= 0).any():
        raise ValueError("cell lengths must be three finite positive values in angstrom")
    if train_end < 2 or validation_end - train_end < 2:
        raise ValueError("train and validation splits must each contain at least two frames")
    frames, symbols = read_xyz(source)
    if len(frames) - validation_end < 2:
        raise ValueError("test split must contain at least two frames")
    bounds = (0, train_end, validation_end, len(frames))
    ranges = [[start, end] for start, end in zip(bounds, bounds[1:])]
    lengths = [end - start for start, end in ranges]
    q = np.zeros((len(ranges), max(lengths), ATOM_COUNT, 3), dtype=np.float32)
    for index, (start, end) in enumerate(ranges):
        coordinates = np.stack(frames[start:end])
        # Recover continuous motion from consecutive 1 fs steps within each split.
        steps = np.diff(coordinates, axis=0)
        steps -= cell * np.rint(steps / cell)
        q[index, 0] = coordinates[0]
        q[index, 1:end-start] = coordinates[0] + np.cumsum(steps, axis=0)

    numbers = torch.tensor([atomic_numbers[symbol] for symbol in symbols])
    splits = torch.arange(len(ranges))
    times = torch.arange(q.shape[1], dtype=torch.float64) + torch.tensor(bounds[:-1])[:, None]
    data = AtomicTrajectories(dict(
        q=torch.from_numpy(q), times=times, frame_lengths=torch.tensor(lengths),
        atomic_numbers=numbers, masses=torch.tensor(atomic_masses[numbers.numpy()], dtype=torch.float32),
        mask=torch.ones(ATOM_COUNT, dtype=torch.bool), group_ids=splits, splits=splits,
        system_ids=torch.zeros_like(splits), cell=torch.from_numpy(np.diag(cell)),
        pbc=torch.ones(3, dtype=torch.bool),
        metadata=dict(
            dataset="Li3PS4", representation="cartesian_positions",
            units=dict(length="angstrom", time="fs", mass="u"),
            periodic=True, unwrapped=True, source_frame_ranges=ranges,
            source_file=source.name,
        ),
    ))
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=".li3ps4-", dir=output.parent) as temporary:
        torch.save(data.values, temporary)
        temporary.flush()
        os.link(temporary.name, output)
    print(f"{output} | train={lengths[0]} val={lengths[1]} test={lengths[2]} | dt=1 fs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Dryad lps.long.xyz")
    parser.add_argument("--output", type=Path, required=True, help="New trajectory .pt file")
    parser.add_argument("--train-end", type=int, required=True, help="First validation frame, zero-based")
    parser.add_argument("--validation-end", type=int, required=True, help="First test frame, zero-based")
    parser.add_argument("--cell", type=float, nargs=3, default=CELL_LENGTHS,
                        help="Orthorhombic lattice lengths in angstrom (default: %(default)s)")
    args = parser.parse_args()
    try:
        prepare(args.input, args.output, args.train_end, args.validation_end, args.cell)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
