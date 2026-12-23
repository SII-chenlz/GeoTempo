"""Cartesian scalar/vector spatial messages and cached causal time attention."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ._factorized_history import FactorizedHistoryAttention
from ._local_flow import GroupedFlowAttention
from ._local_history import GroupedHistoryAttention
from ._vendor.cartesian import MBI
from .causal import attend, attend_same_atom, attend_values, rotate_pairs, validate_stride
from .features import PairInteraction
from .model import EquivariantReadout
from .atomic_flow import center_coordinates


CLOCK_FEATURES = ("flow_progress", "sin_pi_progress", "log_scaled_physical_lag")


@dataclass
class AtomicConfig:
    width: int = 128
    condition_layers: int = 3
    flow_layers: int = 5
    heads: int = 8
    radial_basis: int = 32
    cutoff: float = 5.0
    length_scale: float = 1.0
    time_scale: float = 1.0
    mass_scale: float = 1.0
    vector_norm: bool = True
    edge_coupling: str = "independent_orthogonal"
    # The factorized ablation changes history encoding and keeps same-atom flow attention.
    flow_history_query: str = "dynamic"
    local_attention: bool = False

    def __post_init__(self):
        if self.edge_coupling != "independent_orthogonal":
            raise ValueError("edge coupling must be independent_orthogonal; earlier weights require their original code")
        if self.flow_history_query not in ("dynamic", "fixed", "same_atom", "factorized"):
            raise ValueError("flow_history_query must be dynamic, fixed, same_atom or factorized")
        if type(self.local_attention) is not bool:
            raise ValueError("local_attention must be a boolean")
        if any(type(x) is not int or x < 1 for x in
               (self.width, self.condition_layers, self.flow_layers, self.heads, self.radial_basis)):
            raise ValueError("network dimensions must be positive integers")
        if self.width % self.heads or (self.width//self.heads) % 2:
            raise ValueError("width must divide into even-dimensional attention heads")
        if not all(math.isfinite(x) and x > 0 for x in (self.cutoff, self.length_scale, self.time_scale, self.mass_scale)):
            raise ValueError("physical scales and cutoff must be finite and positive")


class AtomicLayer(nn.Module):
    def __init__(self, config, index, depth, *, activation_checkpointing=False):
        super().__init__()
        c = self.config = config
        self.activation_checkpointing = activation_checkpointing
        self.spatial = MBI(c.heads, c.width, nn.SiLU(), c.cutoff, c.vector_norm and index > 0)
        if index == depth-1:
            del self.spatial.receiver_linear
            del self.spatial.sender_linear
            del self.spatial.coupling_linear
            del self.spatial.f_linear
        self.norm = nn.LayerNorm(c.width, elementwise_affine=False)
        self.condition = nn.Linear(c.width, 2*c.width)
        self.qkv = nn.Linear(c.width, 3*c.width)
        self.vector_value = nn.Linear(c.width, c.width, bias=False)
        self.scalar_out = nn.Linear(c.width, c.width)
        self.vector_out = nn.Linear(c.width, c.width, bias=False)
        self.transition = nn.Sequential(nn.LayerNorm(c.width), nn.Linear(c.width, 4*c.width), nn.SiLU(), nn.Linear(4*c.width, c.width))

    def project_history_query(self, scalar, frame):
        width, heads = self.config.width, self.config.heads
        query = nn.functional.linear(self.norm(scalar), self.qkv.weight[:width], self.qkv.bias[:width])
        return rotate_pairs(query.unflatten(-1, (heads, width//heads)).transpose(1, 2), frame)

    def forward(self, scalar, vector, edges, geometry, mask, condition, frame, allowed, cache=None,
                update_edge=True, *, history_query=None, history_attention=None, flow_attention=None):
        b, f, n, d = scalar.shape
        spatial_inputs = (scalar.flatten(0, 2), vector.flatten(0, 2), geometry.edge_index,
                          geometry.distances, edges, geometry.directions)
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            scalar, vector, edges = checkpoint(self.spatial, *spatial_inputs, use_reentrant=False,
                                               update_edge=update_edge)
        else:
            scalar, vector, edges = self.spatial(*spatial_inputs, update_edge=update_edge)
        scalar, vector = scalar.reshape(b, f*n, d), vector.reshape(b, f*n, 3, d)
        scale, shift = self.condition(condition.flatten(1, 2)).chunk(2, -1)
        normalized = self.norm(scalar)*(1+scale)+shift
        q, k, value = self.qkv(normalized).reshape(b, f*n, 3, self.config.heads, d//self.config.heads).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = rotate_pairs(q, frame), rotate_pairs(k, frame)
        vector_value = self.vector_value(vector).reshape(b, f*n, 3, self.config.heads, d//self.config.heads).permute(0, 3, 1, 2, 4).flatten(-2)
        if history_attention is not None:
            scalar_update, vector_update = history_attention(q, k, value, vector_value)
        elif flow_attention is not None:
            scalar_update, vector_update = flow_attention(q, k, value, vector_value, cache, history_query)
        elif cache is not None and self.config.flow_history_query in ("same_atom", "factorized"):
            scalar_update, vector_update = attend_same_atom(q, k, value, vector_value, cache, mask[:, 0], allowed)
        else:
            if cache is not None:
                k, value, vector_value = [torch.cat((old, new), -2)
                                          for old, new in zip(cache, (k, value, vector_value))]
            history_tokens = 0 if cache is None else cache[0].shape[-2]
            if self.config.flow_history_query != "fixed" and q.is_cuda and q.dtype == torch.float32:
                scalar_update, vector_update = attend_values(q, k, value, vector_value, allowed)
            else:
                scalar_update, weights = attend(q, k, value, allowed, history_query=history_query,
                                                history_tokens=history_tokens)
                vector_update = weights @ vector_value
        vector_update = vector_update.reshape(b, self.config.heads, f*n, 3, d//self.config.heads).permute(0, 2, 3, 1, 4).flatten(-2)
        scalar = scalar+self.scalar_out(scalar_update.transpose(1, 2).flatten(-2))
        vector = vector+self.vector_out(vector_update)
        scalar = scalar+self.transition(scalar)
        return (scalar.reshape(b, f, n, d)*mask[..., None],
                vector.reshape(b, f, n, 3, d)*mask[..., None, None], edges)


@dataclass
class AtomicCache:
    kv: list
    anchor: torch.Tensor
    anchor_reference: torch.Tensor
    mask: torch.Tensor
    numbers: torch.Tensor
    masses: torch.Tensor
    h: torch.Tensor
    frames: int
    cell: torch.Tensor | None
    pbc: torch.Tensor | None
    prefix_queries: list[torch.Tensor] | None
    last_queries: list[torch.Tensor] | None


class AtomicStack(nn.Module):
    def __init__(self, config, depth, *, activation_checkpointing=False):
        super().__init__()
        c = self.config = config
        self.atom_embedding = nn.Embedding(119, c.width, padding_idx=0)
        self.scalar_input = nn.Sequential(nn.Linear(2, c.width), nn.SiLU(), nn.Linear(c.width, c.width))
        self.vector_input = nn.Linear(2, c.width, bias=False)
        self.clock = nn.Sequential(nn.Linear(len(CLOCK_FEATURES), c.width), nn.SiLU(), nn.Linear(c.width, c.width))
        self.pairs = PairInteraction(c.width, c.radial_basis, c.cutoff, sparse=c.local_attention)
        self.layers = nn.ModuleList(AtomicLayer(c, i, depth, activation_checkpointing=activation_checkpointing)
                                    for i in range(depth))

    def _anchor_reference(self, anchor, mask, geometry, frames, cell, pbc):
        count = mask.sum(-1).clamp_min(1)
        center = (anchor*mask[..., None]).sum(-2)/count[..., None]
        molecular = anchor-center[:, None]
        if cell is None:
            return molecular

        batch, atoms = mask.shape
        periodic = mask.new_ones(batch) if pbc is None else pbc.any(-1)
        receiver, sender = geometry.edge_index
        frame = receiver // atoms
        sample = frame // frames
        # Only edges of the history anchor frame contribute. Directions point from sender to receiver.
        physical_edge = (receiver != sender) | (geometry.distances > 0)
        use = physical_edge & (frame % frames == 0) & periodic[sample]
        atom = sample[use]*atoms + receiver[use] % atoms
        distance = geometry.distances[use]
        weight = self.pairs.cutoff(distance)
        displacement = geometry.directions[use]*distance[:, None]
        total = anchor.new_zeros(batch*atoms, 3).index_add(0, atom, weight[:, None]*displacement)
        norm = anchor.new_zeros(batch*atoms).index_add(0, atom, weight)
        local = (total/(norm[:, None]+torch.finfo(anchor.dtype).eps)).reshape_as(anchor)
        return torch.where(periodic[:, None, None], local, molecular)

    def _run(self, q, s, numbers, masses, mask, h, indices, allowed, anchor, cell=None, pbc=None,
             caches=None, history_queries=None, anchor_reference=None, candidate_edges=None):
        b, f, n = q.shape[:3]
        q, anchor = q/self.config.length_scale, anchor/self.config.length_scale
        valid = mask[:, None].expand(b, f, n)
        q = torch.where(valid[..., None], q, 0)
        anchor = torch.where(mask[..., None], anchor, 0)
        relative = q-anchor[:, None]
        safe_mass = torch.where(mask, masses, self.config.mass_scale)
        mass = (safe_mass/self.config.mass_scale).log()[:, None, :, None].expand(-1, f, -1, -1)
        features = torch.cat((mass, relative.square().sum(-1, keepdim=True)), -1)
        scalar = self.atom_embedding(numbers)[:, None]+self.scalar_input(features)
        s = torch.as_tensor(s, device=q.device, dtype=q.dtype).expand(b, f)
        log_stride = (h/self.config.time_scale).log()[:, None].expand(-1, f)
        clock = torch.stack((s, torch.sin(torch.pi*s), log_stride), -1)
        condition = self.clock(clock)[:, :, None].expand(-1, -1, n, -1)
        scalar = scalar+condition
        frame = indices[:, :, None].expand(-1, -1, n).flatten(1).to(q.dtype)
        flat_cell = None if cell is None else cell[:, None].expand(-1, f, -1, -1).reshape(b*f, 3, 3)/self.config.length_scale
        flat_pbc = None if pbc is None else pbc[:, None].expand(-1, f, -1).reshape(b*f, 3)
        if candidate_edges is None:
            geometry, edges, pair_vectors = self.pairs(q.flatten(0, 1), flat_cell, flat_pbc, valid.flatten(0, 1))
        else:
            geometry, edges, pair_vectors = self.pairs.from_candidates(
                q.flatten(0, 1), valid.flatten(0, 1), candidate_edges)
        history_attention = flow_attention = None
        factorized_history = caches is None and self.config.flow_history_query == "factorized"
        if self.config.local_attention:
            if caches is None:
                spatial_frames = torch.eye(f, device=q.device, dtype=torch.bool) if factorized_history else allowed
                history_attention = GroupedHistoryAttention(geometry.edge_index, spatial_frames, b, n,
                                                            width=self.config.width, element_size=q.element_size())
            else:
                flow_attention = GroupedFlowAttention(geometry.edge_index, allowed, mask,
                                                      width=self.config.width, heads=self.config.heads,
                                                      element_size=q.element_size())
        if factorized_history:
            history_attention = FactorizedHistoryAttention(valid, allowed, frame_attention=history_attention)
        if anchor_reference is None:
            anchor_reference = self._anchor_reference(anchor, mask, geometry, f, cell, pbc)
        reference = anchor_reference[:, None].expand_as(relative)
        vector = self.vector_input(torch.stack((reference, relative), -1))
        vector = vector+pair_vectors.reshape(b, f, n, 3, self.config.width)
        for i, layer in enumerate(self.layers):
            scalar, vector, edges = layer(
                scalar, vector, edges, geometry, valid, condition, frame, allowed,
                None if caches is None else caches[i], i < len(self.layers)-1,
                history_query=None if history_queries is None else history_queries[i],
                history_attention=history_attention, flow_attention=flow_attention)
        return scalar, vector, anchor_reference


class HistoryProjection(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.heads
        self.norm = nn.LayerNorm(config.width)
        self.key_value = nn.Linear(config.width, 2*config.width)
        self.vector_value = nn.Linear(config.width, config.width, bias=False)

    def forward(self, scalar, vector, indices):
        b, f, n, d = scalar.shape
        key, value = self.key_value(self.norm(scalar)).reshape(
            b, f*n, 2, self.heads, d//self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        frame = indices[:, :, None].expand(b, f, n).flatten(1).to(scalar.dtype)
        key = rotate_pairs(key, frame)
        vector = self.vector_value(vector).reshape(b, f*n, 3, self.heads, d//self.heads)
        vector = vector.permute(0, 3, 1, 2, 4).flatten(-2)
        return key, value, vector


class AtomicCausalFlow(nn.Module):
    def __init__(self, config=None, *, centering="none", activation_checkpointing=False):
        super().__init__()
        if centering not in ("none", "geometric_per_frame"):
            raise ValueError("centering must be none or geometric_per_frame")
        self.centering = centering
        c = self.config = config or AtomicConfig()
        self.condition_encoder = AtomicStack(c, c.condition_layers, activation_checkpointing=activation_checkpointing)
        self.flow_encoder = AtomicStack(c, c.flow_layers, activation_checkpointing=activation_checkpointing)
        self.history_projections = nn.ModuleList([HistoryProjection(c) for _ in range(c.flow_layers)])
        self.scalar_norm = nn.LayerNorm(c.width)
        self.readout = EquivariantReadout(c.width)

    def _field(self, scalar, vector, mask):
        field = self.readout(self.scalar_norm(scalar), vector)*self.config.length_scale*mask[:, None, :, None]
        return self._center(field, mask)

    def _center(self, q, mask):
        return center_coordinates(q, mask) if self.centering == "geometric_per_frame" else q

    @staticmethod
    def _atom_attention_mask(frame_allowed, mask):
        """Expand frame visibility to all pairs of valid query/key atoms."""
        n = mask.shape[1]
        query_frames, key_frames = frame_allowed.shape
        allowed = frame_allowed.repeat_interleave(n, 0).repeat_interleave(n, 1)
        return allowed & mask.repeat(1, query_frames)[:, :, None] & mask.repeat(1, key_frames)[:, None, :]

    def encode_history(self, q, numbers, masses, mask, h, cell=None, pbc=None):
        if q.ndim != 4 or q.shape[-1] != 3 or q.shape[1] < 1 or (q.shape[0], q.shape[2]) != mask.shape:
            raise ValueError("history coordinates must be [B,H,N,3] with H >= 1")
        b, f, n = q.shape[:3]
        q = self._center(q, mask)
        anchor = q[:, 0]
        h = validate_stride(h, q)
        frames = torch.arange(f, device=q.device)
        indices = frames.expand(b, f)
        visible_frames = frames[:, None] >= frames[None, :]
        use_frame_mask = self.config.local_attention or self.config.flow_history_query == "factorized"
        allowed = visible_frames if use_frame_mask else self._atom_attention_mask(visible_frames, mask)
        scalar, vector, reference = self.condition_encoder._run(
            q, q.new_ones(b, f), numbers, masses, mask, h, indices, allowed, anchor, cell, pbc)
        kv = [projection(scalar, vector, indices) for projection in self.history_projections]
        prefix_queries = last_queries = None
        if self.config.flow_history_query == "fixed":
            # Clean frame i supplies the history query for target i+1, at that target's RoPE index.
            target_frames = (indices + 1).repeat_interleave(n, dim=1).to(scalar.dtype)
            prefix_queries = [layer.project_history_query(scalar.flatten(1, 2), target_frames)
                              for layer in self.flow_encoder.layers]
            last_queries = [query[:, :, -n:] for query in prefix_queries]
        return AtomicCache(kv, anchor, reference, mask, numbers, masses, h, f, cell, pbc, prefix_queries, last_queries)

    def _predict_targets(self, q, s, cache, frames, queries, *, candidate_edges=None):
        clean_frames = torch.arange(cache.frames, device=q.device)
        history_allowed = clean_frames[None, :] < frames[:, None]
        if self.config.local_attention or self.config.flow_history_query in ("same_atom", "factorized"):
            # Both paths compute current keys within each target frame.
            allowed = history_allowed
        else:
            # Noisy keys are private to their target, including all atoms in that frame.
            frame_allowed = torch.cat((history_allowed, frames[None, :] == frames[:, None]), dim=1)
            allowed = self._atom_attention_mask(frame_allowed, cache.mask)
        scalar, vector, _ = self.flow_encoder._run(
            self._center(q, cache.mask), s, cache.numbers, cache.masses, cache.mask, cache.h,
            frames.expand(len(q), -1), allowed, cache.anchor, cache.cell, cache.pbc, cache.kv,
            history_queries=queries, anchor_reference=cache.anchor_reference, candidate_edges=candidate_edges)
        return self._field(scalar, vector, cache.mask)

    def predict_prefixes_cached(self, noisy, clocks, cache):
        """Predict targets 1 through H in parallel given the clean frames 0 through H-1."""
        b, n = cache.mask.shape
        if noisy.shape != (b, cache.frames, n, 3):
            raise ValueError("noisy coordinates must be [B,H,N,3] matching the encoded history")
        clocks = torch.as_tensor(clocks, device=noisy.device, dtype=noisy.dtype)
        if clocks.shape != (b, cache.frames):
            raise ValueError("prefix clocks must be [B,H]")
        frames = torch.arange(1, cache.frames + 1, device=noisy.device)
        return self._predict_targets(noisy, clocks, cache, frames, cache.prefix_queries)

    def predict_cached(self, q, s, cache, *, candidate_edges=None):
        """Predict the next frame using all completed frames in the cache."""
        b, n = cache.mask.shape
        if q.shape != (b, n, 3):
            raise ValueError("current coordinates must be [B,N,3] matching the encoded history")
        s = torch.as_tensor(s, device=q.device, dtype=q.dtype)
        if s.ndim == 1:
            s = s[:, None]
        frames = torch.full((1,), cache.frames, device=q.device, dtype=torch.long)
        return self._predict_targets(q[:, None], s.expand(b, 1), cache, frames, cache.last_queries,
                                     candidate_edges=candidate_edges)[:, 0]

    def forward(self, q_s, s, q_history, atomic_numbers, masses, h, mask=None, *, cell=None, pbc=None):
        b, n = q_s.shape[:2]
        numbers = torch.as_tensor(atomic_numbers, device=q_s.device, dtype=torch.long)
        mass = torch.as_tensor(masses, device=q_s.device, dtype=q_s.dtype)
        numbers, mass = numbers.expand(b, n), mass.expand(b, n)
        mask = numbers > 0 if mask is None else torch.as_tensor(mask, device=q_s.device, dtype=torch.bool).expand(b, n)
        if cell is not None:
            cell = torch.as_tensor(cell, device=q_s.device, dtype=q_s.dtype).expand(b, 3, 3)
            pbc = torch.ones(b, 3, dtype=torch.bool, device=q_s.device) if pbc is None else torch.as_tensor(pbc, device=q_s.device, dtype=torch.bool).expand(b, 3)
        return {"dq_ds": self.predict_cached(q_s, s, self.encode_history(q_history, numbers, mass, mask, h, cell, pbc))}

    def parameter_counts(self):
        stacks = (self.condition_encoder, self.flow_encoder)
        spatial = sum(sum(p.numel() for p in stack.pairs.parameters())
                      + sum(p.numel() for layer in stack.layers for p in layer.spatial.parameters()) for stack in stacks)
        temporal = sum(p.numel() for stack in stacks for layer in stack.layers
                       for name, p in layer.named_parameters() if not name.startswith("spatial."))
        temporal += sum(p.numel() for p in self.history_projections.parameters())
        total = sum(p.numel() for p in self.parameters())
        condition = sum(p.numel() for p in self.condition_encoder.parameters())
        return dict(condition=condition, flow=total-condition, spatial=spatial, temporal=temporal,
                    input_readout=total-spatial-temporal, total=total)
