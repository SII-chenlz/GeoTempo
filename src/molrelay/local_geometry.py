"""Target-radius geometry supervision of estimated clean endpoints."""

import math

import numpy as np
import torch

from .periodic import periodic_edges, periodic_geometry


def _sample_box(cell, pbc, sample):
    return (cell[sample] if cell is not None and cell.ndim == 3 else cell,
            pbc[sample] if pbc is not None and pbc.ndim == 2 else pbc)


def target_radius_pairs(target, atom_mask, cutoff, active=None, *, cell=None, pbc=None):
    """Physical-pair indices; different lattice images can share the same atom indices."""
    pairs, _ = _target_radius_edges(target, atom_mask, cutoff, active, cell, pbc)
    return pairs


def _target_radius_edges(target, atom_mask, cutoff, active, cell, pbc):
    from scipy.spatial import cKDTree
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError('local distance cutoff must be a finite positive length in angstrom')
    b, k, n = target.shape[:3]
    if target.ndim != 4 or target.shape[-1] != 3 or atom_mask.shape != (b, n) or atom_mask.dtype != torch.bool:
        raise ValueError('target positions require [B,K,N,3] and boolean [B,N] atom mask')
    coordinates = target.detach().cpu().double()
    boxes = None if cell is None else cell.detach().cpu().double()
    flags = None if pbc is None else pbc.detach().cpu()
    valid = atom_mask.detach().cpu()
    enabled = torch.ones(b, k, dtype=torch.bool) if active is None else active.detach().cpu()
    edges, shifts = [], []
    for sample in range(b):
        lattice = None
        if boxes is not None or flags is not None:
            lattice, axes = periodic_geometry(*_sample_box(boxes, flags, sample), coordinates)
        atoms = valid[sample].nonzero().flatten()
        if len(atoms) < 2:
            continue
        for frame in enabled[sample].nonzero().flatten().tolist():
            points = coordinates[sample, frame]
            if lattice is None:
                xyz = points[atoms].numpy()
                pairs = cKDTree(xyz).query_pairs(cutoff, eps=0., output_type='ndarray')
                delta = xyz[pairs[:, 0]] - xyz[pairs[:, 1]]
                pairs = pairs[np.einsum('ij,ij->i', delta, delta) < cutoff*cutoff]
                i, j = atoms[torch.from_numpy(pairs)].T
            else:
                i, j, offsets = periodic_edges(points, atoms, lattice, axes, cutoff)
                # Keep one orientation per image; fixed-cell self-image lengths carry no signal.
                keep = i < j
                i, j, offsets = i[keep], j[keep], offsets[keep]
            if len(i):
                edges.append(torch.stack((torch.full_like(i, sample), torch.full_like(i, frame), i, j), dim=1))
                if boxes is not None:
                    shifts.append(torch.zeros(len(i), 3, dtype=torch.long) if lattice is None else offsets)
    if not edges:
        empty = torch.empty(0, 4, dtype=torch.long, device=target.device)
        return empty, None
    image_shifts = torch.cat(shifts).to(target.device) if shifts else None
    return torch.cat(edges).to(target.device), image_shifts


def local_distance_loss(predicted, target, s, atom_mask, min_time, length_scale, cutoff, *, cell=None, pbc=None):
    """Average gated frame neighbor errors with the main objective's atom weights."""
    b, k = predicted.shape[:2]
    active = s > min_time
    if not active.any():
        return predicted.sum()*0.
    pairs, shifts = _target_radius_edges(target, atom_mask, cutoff, active, cell, pbc)
    if not len(pairs):
        return predicted.sum()*0.
    batch, frame, i, j = pairs.unbind(-1)
    offsets = torch.stack((predicted[batch, frame, i]-predicted[batch, frame, j],
                           target[batch, frame, i]-target[batch, frame, j]), dim=1)
    if shifts is not None:
        # Apply the target-selected image to both endpoints in their common unwrapped frame.
        imaged = shifts.any(dim=-1)
        lattice = cell.to(offsets).expand(b, 3, 3)[batch[imaged]]
        shift_vectors = torch.bmm(shifts[imaged, None].to(offsets), lattice)
        offsets[imaged] = offsets[imaged] - shift_vectors
    pred_distance, true_distance = torch.linalg.vector_norm(offsets, dim=-1).unbind(1)
    error = ((pred_distance-true_distance)/length_scale).square()
    flat = batch*k+frame
    sums = error.new_zeros(b*k).scatter_add(0, flat, error)
    counts = torch.bincount(flat, minlength=b*k).clamp_min(1)
    per_frame = (sums/counts).reshape(b, k)
    weights = atom_mask.sum(-1)[:, None].expand(b, k)
    return (per_frame*active*weights).sum()/weights.sum().clamp_min(1)
