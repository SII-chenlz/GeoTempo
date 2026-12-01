"""Flow attention over current-frame neighbors and same-atom history."""

import math

import torch
from torch.nn.functional import pad

from ._local_history import _KV_BLOCK_BYTES, _has_nonfinite, _pack, _unpack
from .causal import _masked_softmax


# Bound the number of small matrices per spatial BMM as well as their storage.
_MAX_BMM_BATCH = 65_535


class GroupedFlowAttention:
    """Reuse packed cutoff indices and causal visibility across all Flow layers."""

    def __init__(self, spatial_edges, history_allowed, atom_mask, *, width, heads, element_size):
        self.atom_mask = atom_mask
        self.history_allowed = history_allowed
        batch, atoms = atom_mask.shape
        frames = history_allowed.size(0)
        receive, send = spatial_edges
        degree = receive.bincount(minlength=batch * frames * atoms)
        starts = degree.cumsum(0) - degree
        senders = pad(send[receive.argsort(stable=True)], (0, 1))
        rows = atom_mask[:, None].expand(-1, frames, -1).flatten().nonzero().flatten()
        rows = rows[degree[rows].argsort(descending=True, stable=True)]
        counts = degree[rows].tolist()
        bytes_per_slot = 5 * width * element_size  # Key, scalar value and three vector components.
        rows_per_bmm = max(1, _MAX_BMM_BATCH // heads)
        self.blocks = []
        first = 0
        while first < len(counts):
            slots_per_row = max(1, counts[first])
            capacity = max(1, _KV_BLOCK_BYTES // (slots_per_row * bytes_per_slot))
            end = min(first + min(capacity, rows_per_bmm), len(counts))
            queries = rows[first:end]
            slots = torch.arange(slots_per_row, device=spatial_edges.device)
            num_neighbors = degree[queries, None]
            valid = slots < num_neighbors
            # Each image keeps its own slot. Pad with the first key, or a dummy key for empty rows.
            offsets = starts[queries, None] + torch.where(valid, slots, 0)
            keys = senders[torch.where(num_neighbors > 0, offsets, send.numel())]
            visible_history = history_allowed[queries // atoms % frames]
            self.blocks.append((queries, keys, torch.cat((valid, visible_history), dim=-1)))
            first = end

    def __call__(self, query, key, scalar, vector, cache, history_query=None):
        batch, atoms = self.atom_mask.shape
        frames = self.history_allowed.size(0)
        history_key, history_scalar, history_vector = cache
        values = torch.cat((scalar, vector), dim=-1)
        time_query = _atom_time(query if history_query is None else history_query, atoms)
        time_key = _atom_time(history_key, atoms)
        time_values = _atom_time(torch.cat((history_scalar, history_vector), dim=-1), atoms)

        projections = (query, key, values, history_key, time_values)
        if history_query is not None:
            projections += (history_query,)
        with torch.no_grad():
            isolate = query.numel() > 0 and _has_nonfinite(x for x in projections if x.numel())
        if isolate:
            # The model supplies contiguous prefixes of the completed frames.
            lengths = self.history_allowed.sum(dim=-1).tolist()
            time_values = time_values.masked_fill(~self.atom_mask[:, None, :, None, None], 0)
            time_scores = _prefix_scores(time_query, time_key, lengths)
        else:
            time_scores = time_query @ time_key.transpose(-1, -2)

        heads = tuple(x.transpose(0, 1).flatten(1, 2) for x in (query, key, values))
        space, time_weights = _GroupedFlow.apply(*heads, time_scores.permute(1, 0, 3, 2, 4).flatten(1, 3),
                                                self, isolate)
        time_weights = time_weights.unflatten(1, (batch, frames, atoms)).permute(1, 0, 3, 2, 4)
        if isolate:
            time = _prefix_values(time_weights, time_values, lengths)
        else:
            time = time_weights @ time_values
        result = space.unflatten(1, (batch, frames * atoms)).transpose(0, 1) + time.transpose(2, 3).flatten(2, 3)
        return result.split((scalar.size(-1), vector.size(-1)), dim=-1)


def _atom_time(projection, atoms):
    return projection.unflatten(2, (-1, atoms)).transpose(2, 3)


def _prefix_scores(query, key, lengths):
    return torch.cat([
        pad(_PrefixProduct.apply(query[..., frame:frame + 1, :], key[..., :length, :].transpose(-1, -2)),
            (0, key.size(-2) - length))
        for frame, length in enumerate(lengths)
    ], dim=-2)


def _prefix_values(weights, values, lengths):
    return torch.cat([
        _PrefixProduct.apply(weights[..., frame:frame + 1, :length], values[..., :length, :])
        for frame, length in enumerate(lengths)
    ], dim=-2)


class _PrefixProduct(torch.autograd.Function):
    """Prevent zero gradients on unused prefixes from multiplying nonfinite operands."""

    @staticmethod
    def forward(ctx, left, right):
        ctx.save_for_backward(left, right)
        return left @ right

    @staticmethod
    def backward(ctx, grad):
        left, right = ctx.saved_tensors
        active = grad.ne(0).any(dim=-1, keepdim=True)
        grad_left = grad @ right.masked_fill(~active, 0).transpose(-1, -2)
        grad_right = left.masked_fill(~active, 0).transpose(-1, -2) @ grad
        return grad_left, grad_right


def _block_attention(projections, block, scale, isolate, active=None):
    query, key, values, time_scores = projections
    rows, keys, allowed = block
    heads = query.size(0)
    query = _pack(query, rows[:, None])
    key, values = _pack(key, keys), _pack(values, keys)
    time_scores = _pack(time_scores, rows[:, None])
    space_slots = keys.size(1)
    valid = None
    if isolate:
        valid = allowed[:, :space_slots].repeat(heads, 1)[..., None]
        if active is not None:
            valid = valid & active
            query = query.masked_fill(~active, 0)
            time_scores = time_scores.masked_fill(~active, 0)
        key, values = key.masked_fill(~valid, 0), values.masked_fill(~valid, 0)

    space_scores = torch.bmm(query, key.transpose(1, 2))
    scores = torch.cat((space_scores, time_scores), dim=-1).unflatten(0, (heads, rows.numel()))
    if scores.dtype in (torch.float16, torch.bfloat16):
        scores = scores.float()
    weights = _masked_softmax(scores * scale, allowed[None, :, None])
    return query, key, values, weights, valid


def _write_block(projections, block, scale, isolate, space, time_weights):
    rows, keys, _ = block
    _, _, values, weights, _ = _block_attention(projections, block, scale, isolate)
    spatial, temporal = weights.flatten(0, 1).split((keys.size(1), time_weights.size(-1)), dim=-1)
    update = torch.bmm(spatial.to(values.dtype), values)
    space.index_copy_(1, rows, _unpack(update, space.size(0)))
    time_weights.index_copy_(1, rows, _unpack(temporal.to(time_weights.dtype), space.size(0)))


def _backward_block(projections, block, scale, isolate, grad_outputs, gradients):
    rows, keys, allowed = block
    grad_space, grad_time = (_pack(x, rows[:, None]) for x in grad_outputs)
    active = None
    if isolate:
        active = grad_space.ne(0).any(-1, keepdim=True) | grad_time.ne(0).any(-1, keepdim=True)
    query, key, values, weights, valid = _block_attention(projections, block, scale, isolate, active)
    grad_query, grad_key, grad_values, grad_scores = gradients
    heads = grad_query.size(0)
    grad_probability = torch.bmm(grad_space, values.transpose(1, 2))
    grad_weights = torch.cat((grad_probability.to(weights.dtype), grad_time.to(weights.dtype)), dim=-1)
    grad_weights = grad_weights.unflatten(0, (heads, rows.numel()))
    invisible = ~allowed[None, :, None]
    # A masked future value can overflow its unused gradient even when its projection is finite.
    grad_weights.masked_fill_(invisible, 0)
    mean = (weights * grad_weights).sum(-1, keepdim=True)
    logit_gradient = ((grad_weights - mean) * weights * scale).masked_fill_(invisible, 0)
    lengths = (keys.size(1), grad_time.size(-1))
    grad_space_scores, grad_time_scores = logit_gradient.flatten(0, 1).split(lengths, dim=-1)

    grad_space_scores = grad_space_scores.to(query.dtype)
    spatial = weights.flatten(0, 1)[..., :keys.size(1)]
    grad_query.index_copy_(1, rows, _unpack(torch.bmm(grad_space_scores, key), heads))
    grad_scores.index_copy_(1, rows, _unpack(grad_time_scores.to(grad_scores.dtype), heads))
    key_update = torch.bmm(grad_space_scores.transpose(1, 2), query)
    value_update = torch.bmm(spatial.to(values.dtype).transpose(1, 2), grad_space)
    if valid is not None:
        key_update.masked_fill_(~valid, 0)
        value_update.masked_fill_(~valid, 0)
    grad_key.index_add_(1, keys.flatten(), _unpack(key_update, heads))
    grad_values.index_add_(1, keys.flatten(), _unpack(value_update, heads))


class _GroupedFlow(torch.autograd.Function):
    """Recompute the packed spatial tensors, retaining only projections and temporal scores."""

    @staticmethod
    def forward(ctx, query, key, values, time_scores, layout, isolate):
        scale = 1 / math.sqrt(query.size(-1))
        space = torch.zeros_like(values)
        time_weights = torch.zeros_like(time_scores)
        projections = (query, key, values, time_scores)
        for block in layout.blocks:
            _write_block(projections, block, scale, isolate, space, time_weights)
        ctx.save_for_backward(*projections)
        ctx.layout, ctx.scale, ctx.isolate = layout, scale, isolate
        return space, time_weights

    @staticmethod
    def backward(ctx, grad_space, grad_time):
        projections = ctx.saved_tensors
        gradients = tuple(torch.zeros_like(x) for x in projections)
        for block in ctx.layout.blocks:
            _backward_block(projections, block, ctx.scale, ctx.isolate, (grad_space, grad_time), gradients)
        return *gradients, None, None
