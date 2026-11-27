"""Fixed-cell periodic geometry with row-vector lattice convention."""

from ase.neighborlist import primitive_neighbor_list

import torch


def periodic_geometry(cell, pbc, like):
    """Validate one fixed cell shared by a batch. Cell rows are lattice vectors."""
    flags = torch.as_tensor([cell is not None]*3 if pbc is None else pbc, device=like.device)
    if flags.shape != (3,) or flags.dtype != torch.bool:
        raise ValueError("pbc must contain three boolean axis flags")
    if not flags.any():
        return None, flags
    if cell is None:
        raise ValueError("periodic axes require a fixed [3,3] cell")
    cell = torch.as_tensor(cell, dtype=like.dtype, device=like.device)
    if cell.shape != (3, 3) or not torch.isfinite(cell).all():
        raise ValueError("cell must be a finite [3,3] matrix of row lattice vectors")
    check = cell.detach()
    singular = torch.linalg.svdvals(check.cpu() if check.device.type == "mps" else check)
    if singular[-1] <= torch.finfo(cell.dtype).eps*singular[0]*100:
        raise ValueError("cell must be nonsingular and well-conditioned")
    return cell, flags


def wrap_positions(positions, cell=None, pbc=None):
    """Wrap periodic fractional coordinates to [0,1), preserving other axes."""
    cell, flags = periodic_geometry(cell, pbc, positions)
    if cell is None:
        return positions
    fractional = positions@torch.linalg.inv(cell)
    shifts = torch.floor(fractional)*flags.to(positions.dtype)
    return positions-shifts@cell


def periodic_edges(points, atoms, cell, flags, cutoff, *, self_interaction=False):
    """Directed ASE edges for one frame: sender j at x[j] + S @ cell, receiver i."""
    # Only the discrete topology leaves autograd; callers reconstruct vectors in torch.
    positions = points[atoms].detach().cpu().double().numpy()
    box = cell.detach().cpu().double().numpy()
    i, j, shifts = primitive_neighbor_list(
        "ijS", flags.cpu().numpy(), box, positions, cutoff, self_interaction=self_interaction)
    i = torch.as_tensor(i, dtype=torch.long, device=atoms.device)
    j = torch.as_tensor(j, dtype=torch.long, device=atoms.device)
    return atoms[i], atoms[j], torch.as_tensor(shifts, dtype=torch.long, device=atoms.device)


@torch.no_grad()
def shared_orthorhombic_box(cells, pbc, cutoff):
    """Return shared box lengths and flags when one periodic image per pair suffices."""
    if cells.shape[1:] != (3, 3) or cells.requires_grad or (pbc is not None and (
            pbc.dtype != torch.bool or pbc.shape != (len(cells), 3))):
        return None
    cell = cells[0]
    lengths = cell.diagonal()
    flags = pbc[0] if pbc is not None else cells.new_ones(3, dtype=torch.bool)
    suitable = ((cells == cell).all() & torch.isfinite(lengths).all()
                & (cell == lengths.diag()).all() & (lengths > 0).all()
                & flags.any() & ((lengths > 2*cutoff) | ~flags).all())
    if pbc is not None:
        suitable = suitable & (pbc == flags).all()
    return (lengths, flags) if suitable else None


@torch.no_grad()
def orthorhombic_periodic_edges(positions, mask, lengths, pbc, cutoff):
    """Build sparse directed edges for a shared box with a unique minimum image."""
    atoms = positions.size(1)
    # Bound the dense scratch space independently of the number of frames.
    frames_per_block = max(1, (2**20)//(atoms*atoms))
    lengths = lengths.double()
    edges, shifts = [], []
    for start in range(0, len(positions), frames_per_block):
        stop = start + frames_per_block
        points = positions[start:stop].double()
        delta = points[:, :, None, :] - points[:, None, :, :]
        images = torch.round(delta/lengths) * pbc
        distance = (delta - images*lengths).square().sum(-1)
        allowed = distance < cutoff**2
        if mask is not None:
            valid = mask[start:stop]
            allowed = allowed & valid[:, :, None] & valid[:, None, :]
        frame, receive, send = allowed.nonzero(as_tuple=True)
        offsets = (frame + start)*atoms
        edges.append(torch.stack((receive + offsets, send + offsets)))
        shifts.append(images[frame, receive, send].long())
    return torch.cat(edges, dim=1), torch.cat(shifts)


def unwrap_with_images(positions, image_flags, cell, pbc):
    cell, flags = periodic_geometry(cell, pbc, positions)
    images = torch.as_tensor(image_flags, device=positions.device)
    if (cell is None or images.shape != positions.shape or not torch.isfinite(images).all()
            or not torch.equal(images, images.round())):
        raise ValueError("image_flags must be finite integers with the positions shape and a periodic cell")
    if (images[..., ~flags] != 0).any():
        raise ValueError("image flags must be zero on nonperiodic axes")
    return positions+images.to(positions.dtype)@cell
