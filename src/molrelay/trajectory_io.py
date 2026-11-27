"""Portable XYZ trajectories with coordinates in angstroms."""

from pathlib import Path
import json

import numpy as np
import torch


ELEMENTS = ("X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
            "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd "
            "Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac "
            "Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og").split()


def _array(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def write_xyz_frames(handle, coordinates, atomic_numbers, *, times=None, time_unit=None,
                     trajectory=0, sample=0, seed=2026, source='', start_frame=0,
                     history_frames=0, stride=1, cell=None, pbc=None, sampling=None):
    """Append one independent trajectory to an extended XYZ stream."""
    q, numbers = _array(coordinates), _array(atomic_numbers)
    if (q.ndim != 3 or q.shape[-1] != 3 or min(q.shape[:2]) < 1 or
            numbers.shape != (q.shape[1],) or numbers.dtype.kind not in 'iu' or
            np.any((numbers < 1) | (numbers >= len(ELEMENTS))) or not np.isfinite(q).all()):
        raise ValueError('XYZ requires finite coordinates and valid elements without padding')
    if times is not None:
        times = _array(times)
        if times.shape != (len(q),) or not np.isfinite(times).all() or time_unit not in ('fs', 'ps', 'ns'):
            raise ValueError('XYZ requires finite timestamps and a physical time unit')
    boundary = 'pbc="F F F"'
    if cell is not None:
        cell = _array(cell)
        pbc = _array(pbc) if pbc is not None else np.ones(3, dtype=bool)
        if cell.shape != (3, 3) or not np.isfinite(cell).all() or pbc.shape != (3,):
            raise ValueError('invalid XYZ cell or periodic flags')
        boundary = 'Lattice="'+' '.join(f'{x:.12g}' for x in cell.ravel())+'" pbc="'+' '.join('T' if x else 'F' for x in pbc)+'"'
    schedule = ''.join(f' {key}={value}' for key, value in (sampling or {}).items())
    for frame, positions in enumerate(q):
        clock = '' if times is None else f' Time={times[frame]:.12g} time_unit={time_unit}'
        comment = (f'Properties=species:S:1:pos:R:3 trajectory={trajectory} sample={sample} '
                   f'seed={seed} frame={frame} start_frame={start_frame} history_frames={history_frames} '
                   f'stride={stride} length_unit=angstrom source={json.dumps(str(source), ensure_ascii=False)} '
                   f'{boundary}{clock}{schedule}')
        handle.write(f'{len(numbers)}\n{comment}\n')
        for number, (x, y, z) in zip(numbers, positions):
            handle.write(f'{ELEMENTS[int(number)]} {x:.9f} {y:.9f} {z:.9f}\n')


def write_xyz(path, coordinates, atomic_numbers, *, times=None, time_unit=None):
    """Write one trajectory without overwriting an existing file."""
    # Validate before opening so malformed inputs leave no output behind.
    import io
    buffer = io.StringIO()
    write_xyz_frames(buffer, coordinates, atomic_numbers, times=times, time_unit=time_unit)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        handle.write(buffer.getvalue())
    return path
