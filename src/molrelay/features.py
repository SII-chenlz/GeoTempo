"""Relative position features in dimensionless network units."""

from dataclasses import dataclass

import torch
from torch import nn

from ._vendor.cartesian import CosineCutoff
from .local_geometry import target_radius_pairs
from .periodic import orthorhombic_periodic_edges, periodic_edges, periodic_geometry, shared_orthorhombic_box


class ExpNormRBF(nn.Module):
    """Gaussian expansion of exp(-distance) with directly trainable coefficients."""

    def __init__(self, num_rbf, reference_high):
        super().__init__()
        end = torch.exp(torch.tensor(-reference_high, dtype=torch.float32))
        self.mu = nn.Parameter(torch.linspace(1., float(end), num_rbf))
        spacing = 2.*(1.-end)/torch.arange(1, num_rbf+1, dtype=torch.float32)
        self.beta = nn.Parameter(spacing.square().reciprocal())

    def forward(self, distance):
        transformed = torch.exp(-distance.unsqueeze(-1))
        return torch.exp(-self.beta*(transformed-self.mu).square())


@dataclass
class PairGeometry:
    edge_index: torch.Tensor
    distances: torch.Tensor
    directions: torch.Tensor


def relative_pairs(positions, mask=None, *, cutoff=None):
    frames, atoms, _ = positions.shape
    # Choose edges without saving dense pair geometry for backward.
    with torch.no_grad():
        if cutoff is None:
            keep = torch.ones((frames, atoms, atoms), device=positions.device, dtype=torch.bool)
        else:
            keep = torch.linalg.vector_norm(positions[:, :, None] - positions[:, None, :], dim=-1) < cutoff
        if mask is not None:
            keep &= mask[:, :, None] & mask[:, None, :]
        frame, receive, send = keep.nonzero(as_tuple=True)
    offset = frame * atoms
    edges = torch.stack((receive + offset, send + offset))
    flat = positions.flatten(0, 1)
    return _geometry(edges, flat[edges[0]] - flat[edges[1]])


def _sparse_relative_pairs(positions, mask, cutoff):
    # Radius supervision uses cKDTree for unique pairs. The graph also needs reverse and self edges.
    if mask is None:
        mask = positions.new_ones(positions.shape[:2], dtype=torch.bool)
    frame, _, first, second = target_radius_pairs(positions[:, None], mask, cutoff).unbind(-1)
    offset = frame * positions.size(1)
    first, second = first + offset, second + offset
    self_edges = mask.flatten().nonzero(as_tuple=True)[0]
    receive = torch.cat((first, second, self_edges))
    send = torch.cat((second, first, self_edges))
    flat = positions.flatten(0, 1)
    # A self displacement is identically zero, including its coordinate gradient.
    relative = (flat[receive] - flat[send]).masked_fill((receive == send)[:, None], 0)
    return _geometry(torch.stack((receive, send)), relative)


def _periodic_pairs(positions, mask, cell, flags, cutoff):
    edges, vectors = [], []
    n = positions.shape[1]
    for frame, points in enumerate(positions):
        atoms = torch.arange(n, device=points.device) if mask is None else mask[frame].nonzero().flatten()
        i, j, shifts = periodic_edges(points, atoms, cell, flags, cutoff, self_interaction=True)
        # ASE includes one zero-image self-loop and all physical self-images.
        delta = (points[i]-points[j]).masked_fill((i == j)[:, None], 0)
        vectors.append(delta - shifts.to(points.dtype) @ cell)
        edges.append(torch.stack((i, j)) + frame*n)
    return _geometry(torch.cat(edges, dim=1), torch.cat(vectors))


def _geometry(edges, relative):
    distances = torch.linalg.vector_norm(relative, dim=-1)
    directions = relative/distances.clamp_min(torch.finfo(relative.dtype).eps)[:, None]
    return PairGeometry(edges, distances, directions)


class PairInteraction(nn.Module):
    """Invariant radial edges and equivariant direction aggregation."""

    def __init__(self, width, radial_basis, cutoff, *, sparse=False):
        super().__init__()
        self.sparse = sparse
        self.radial = ExpNormRBF(radial_basis, cutoff)
        self.cutoff = CosineCutoff(cutoff)
        self.edge_mlp = nn.Sequential(nn.Linear(radial_basis, width), nn.SiLU(), nn.Linear(width, width))
        self.vector_gates = nn.Linear(width, width)

    def from_candidates(self, positions, mask, edge_index):
        """Recompute nonperiodic geometry on a fixed superset of valid pairs.

        Both the initial vectors and every MBI message are cutoff-gated.
        The nonperiodic normalization depends on valid atoms, not edge count.
        """
        flat = positions.flatten(0, 1)
        i, j = edge_index
        geometry = _geometry(edge_index, flat[i] - flat[j])
        return self._features(positions, mask, geometry, periodic=False)

    def forward(self, positions, cell=None, pbc=None, mask=None):
        if cell is not None and cell.ndim == 3:
            if not self.sparse and positions.is_cuda and positions.size(1) <= 1024:
                box = shared_orthorhombic_box(cell, pbc, self.cutoff.cutoff)
                if box is not None:
                    edges, shifts = orthorhombic_periodic_edges(positions, mask, *box, self.cutoff.cutoff)
                    i, j = edges
                    flat = positions.flatten(0, 1)
                    delta = (flat[i] - flat[j]).masked_fill((i == j)[:, None], 0)
                    geometry = _geometry(edges, delta - shifts.to(positions.dtype) @ cell[0])
                    return self._features(positions, mask, geometry, periodic=True)
            results = [self.forward(positions[i:i+1], cell[i], None if pbc is None else pbc[i],
                                    None if mask is None else mask[i:i+1]) for i in range(len(positions))]
            geometry = PairGeometry(torch.cat([value[0].edge_index+i*positions.shape[1] for i, value in enumerate(results)], -1),
                                    torch.cat([value[0].distances for value in results]), torch.cat([value[0].directions for value in results]))
            return geometry, torch.cat([value[1] for value in results]), torch.cat([value[2] for value in results])
        lattice, flags = periodic_geometry(cell, pbc, positions)
        if lattice is None:
            pairs = _sparse_relative_pairs if self.sparse else relative_pairs
            geometry = pairs(positions, mask, cutoff=self.cutoff.cutoff)
        else:
            geometry = _periodic_pairs(positions, mask, lattice, flags, self.cutoff.cutoff)
        return self._features(positions, mask, geometry, periodic=lattice is not None)

    def _features(self, positions, mask, geometry, *, periodic):
        edges = self.edge_mlp(self.radial(geometry.distances))
        vectors = geometry.directions[:, :, None]*self.vector_gates(edges)[:, None]
        weight = self.cutoff(geometry.distances)
        vectors = vectors*weight[:, None, None]
        nodes = positions.shape[0]*positions.shape[1]
        aggregate = vectors.new_zeros(nodes, 3, edges.shape[-1]).index_add(0, geometry.edge_index[0], vectors)
        if not periodic:
            counts = positions.new_full((positions.shape[0],), positions.shape[1]) if mask is None else mask.sum(-1)
            counts = counts.repeat_interleave(positions.shape[1])
        else:
            # The periodic neighborhood repeats identically in any commensurate supercell.
            # Cutoff weights keep the normalization continuous as edges enter or leave.
            counts = weight.new_zeros(nodes).index_add(0, geometry.edge_index[0], weight)
        return geometry, edges, aggregate/counts.clamp_min(1)[:, None, None]
