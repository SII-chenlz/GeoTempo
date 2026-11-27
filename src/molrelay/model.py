"""Invariant-gated equivariant vector readout."""

from torch import nn


class EquivariantReadout(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gates = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.vector_projection = nn.Linear(width, 1, bias=False)

    def forward(self, scalars, vectors):
        return self.vector_projection(vectors * self.gates(scalars).unsqueeze(-2)).squeeze(-1)
