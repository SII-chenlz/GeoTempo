"""Cartesian FERN spatial interactions for MolRelay.

Uses four-term directional attention and separate sender and receiver projections.
"""

import math

import torch
from torch import nn


class CosineCutoff(nn.Module):
    def __init__(self, cutoff):
        super().__init__()
        self.cutoff = cutoff

    def forward(self, distances):
        angle = distances * math.pi / self.cutoff
        envelope = (angle.cos() + 1) * 0.5
        return envelope * (distances < self.cutoff).float()


def _normalize_vectors(vectors, eps):
    magnitudes = torch.linalg.vector_norm(vectors, dim=-2, keepdim=True).clamp_min(eps)
    low = magnitudes.min(dim=-1, keepdim=True).values
    high = magnitudes.max(dim=-1, keepdim=True).values
    radial_scale = (magnitudes - low) / (high - low).clamp_min(eps)
    return radial_scale * (vectors / magnitudes)


class MBI(nn.Module):
    def __init__(self, num_heads, hidden_channels, activation, cutoff, vecnorm):
        super().__init__()
        self.num_heads = num_heads
        self.hidden_channels = hidden_channels
        self.head_dim = hidden_channels // num_heads
        self.eps = 1e-12
        self.layernorm = nn.LayerNorm(hidden_channels)
        self.vec_norm = vecnorm
        self.act = activation
        self.alpha = nn.Parameter(torch.empty(1, num_heads, self.head_dim))
        self.cutoff = CosineCutoff(cutoff)

        self.vec_linear = nn.Linear(hidden_channels, 2 * hidden_channels, bias=False)
        self.receiver_linear = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.sender_linear = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.coupling_linear = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.node_linear = nn.Linear(hidden_channels, hidden_channels)
        self.edge_linear = nn.Linear(hidden_channels, hidden_channels)
        self.tensor_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.part_linear1 = nn.Linear(hidden_channels, 2 * hidden_channels)
        self.part_linear2 = nn.Linear(hidden_channels, 3 * hidden_channels)
        self.f_linear = nn.Linear(hidden_channels, hidden_channels)
        self.reset_parameters()

    def reset_parameters(self):
        self.layernorm.reset_parameters()
        limit = math.sqrt(6.0 / (self.num_heads + self.head_dim))
        nn.init.uniform_(self.alpha, -limit, limit)
        for layer in (self.node_linear, self.edge_linear, self.tensor_proj, self.part_linear1,
                      self.part_linear2, self.receiver_linear, self.sender_linear,
                      self.coupling_linear, self.vec_linear, self.f_linear):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def edge_update(self, node_vector, edge_index, edge_vector, edge_feats):
        receive, send = edge_index
        direction = edge_vector.unsqueeze(-1)
        receiver = self.receiver_linear(node_vector).index_select(0, receive)
        sender = self.sender_linear(node_vector).index_select(0, send)

        # The dot product of the two cross products couples transverse components.
        receiver_cross = torch.linalg.cross(receiver, direction, dim=-2)
        sender_cross = torch.linalg.cross(sender, direction, dim=-2)
        transverse = (receiver_cross * sender_cross).sum(dim=-2)
        return self.act(self.f_linear(edge_feats)) * self.coupling_linear(transverse)

    def message(self, node_scalar, node_vector, edge_index, dist, edge_vector, edge_feats):
        receive, send = edge_index
        direction = edge_vector.unsqueeze(-1)
        sender_vectors = node_vector.index_select(0, send)
        nodes = self.node_linear(node_scalar).unflatten(-1, (self.num_heads, self.head_dim))
        edges = self.act(self.edge_linear(edge_feats)).unflatten(-1, (self.num_heads, self.head_dim))
        along_edge = (sender_vectors * direction).sum(dim=-2)
        directional = self.tensor_proj(along_edge).unflatten(-1, (self.num_heads, self.head_dim))

        sender = nodes.index_select(0, send)
        score = nodes.index_select(0, receive) + sender + edges + directional
        envelope = self.cutoff(dist)
        attention = (self.act(score) * self.alpha).sum(dim=-1) * envelope.unsqueeze(-1)
        scalar_message = (sender * edges * attention.unsqueeze(-1)).flatten(1)
        carry, inject = self.act(self.part_linear1(scalar_message)).chunk(2, dim=-1)
        vector_message = sender_vectors * carry.unsqueeze(-2) + inject.unsqueeze(-2) * direction

        # Apply the cutoff after the biased projections.
        scalar_message = scalar_message * envelope.unsqueeze(-1)
        vector_message = vector_message * envelope[:, None, None]
        scalar_sum = scalar_message.new_zeros(node_scalar.shape).index_add(0, receive, scalar_message)
        vector_sum = vector_message.new_zeros(node_vector.shape).index_add(0, receive, vector_message)
        return scalar_sum, vector_sum, attention

    def node_update(self, node_scalar, node_vector):
        left, right = self.vec_linear(node_vector).chunk(2, dim=-1)
        alignment = (left * right).sum(dim=-2)
        magnitude_cubed = (right.square().sum(dim=-2) + 1e-8).sqrt().pow(3)
        scale, shift, gate = self.part_linear2(node_scalar).chunk(3, dim=-1)
        return (magnitude_cubed + alignment) * scale + shift, left * gate.unsqueeze(-2)

    def forward(self, node_scalar, node_vector, edge_index, dist, edge_feats, edge_vector,
                update_edge: bool = True):
        vectors = _normalize_vectors(node_vector, self.eps) if self.vec_norm else node_vector
        scalar_messages, vector_messages, _ = self.message(
            self.layernorm(node_scalar), vectors, edge_index, dist, edge_vector, edge_feats)
        if update_edge:
            edge_feats = edge_feats + self.edge_update(vectors, edge_index, edge_vector, edge_feats)

        scalars = node_scalar + scalar_messages
        vectors = vectors + vector_messages
        scalar_delta, vector_delta = self.node_update(scalars, vectors)
        return scalars + scalar_delta, vectors + vector_delta, edge_feats
