"""Causal attention that shares each atom's source-frame neighbors across queries."""

import math

import torch

from .causal import _masked_softmax


_MAX_GROUPS = 128
_KV_BLOCK_BYTES = 64 * 1024**2


class GroupedHistoryAttention:
    """Pack each receiving atom's per-frame neighbor edges once for all layers."""

    def __init__(self, spatial_edges, visible_frames, batch, atoms, *, width, element_size):
        self.atoms = atoms
        self.frames = frames = visible_frames.size(0)
        self.visible_frames = visible_frames
        receive, send = spatial_edges
        receive_group = receive // (frames * atoms) * atoms + receive % atoms
        degree = receive_group.bincount(minlength=batch * atoms)
        starts = degree.cumsum(0) - degree
        # Repeated senders remain separate slots so each periodic image has its original weight.
        senders = send[receive_group.argsort(stable=True)]
        groups = degree.argsort(descending=True, stable=True)
        degrees = degree[groups].tolist()
        active_groups = len(degrees) - degrees.count(0)
        times = torch.arange(frames, device=spatial_edges.device)

        # Every slot holds a key, a scalar value and three vector components.
        bytes_per_slot = 5 * width * element_size
        self.blocks = []
        first = 0
        while first < active_groups:
            slots_per_group = degrees[first]
            capacity = max(1, _KV_BLOCK_BYTES // (slots_per_group * bytes_per_slot))
            end = min(first + min(capacity, _MAX_GROUPS), active_groups)
            group = groups[first:end, None]
            slots = torch.arange(slots_per_group, device=spatial_edges.device)
            valid = slots < degree[group]
            # Use each row's first key as padding and mask those slots before softmax.
            keys = senders[starts[group] + torch.where(valid, slots, 0)]
            queries = (group // atoms * frames + times) * atoms + group % atoms
            self.blocks.append((queries, keys, valid))
            first = end

    def __call__(self, query, key, scalar, vector):
        values = torch.cat((scalar, vector), dim=-1)
        query_heads, key_heads, value_heads = (x.transpose(0, 1).flatten(1, 2) for x in (query, key, values))
        result = _GroupedHistory.apply(query_heads, key_heads, value_heads, self)
        result = result.unflatten(1, (query.size(0), query.size(2))).transpose(0, 1)
        return result.split((scalar.size(-1), vector.size(-1)), dim=-1)

    def gather(self, query, key, values, block):
        queries, keys, valid = block
        targets = queries // self.atoms % self.frames
        sources = keys // self.atoms % self.frames
        allowed = self.visible_frames[targets[..., None], sources[:, None, :]] & valid[:, None, :]
        return _pack(query, queries), _pack(key, keys), _pack(values, keys), allowed

    def query_blocks(self, separate_frames):
        if not separate_frames:
            yield from self.blocks
            return
        for queries, keys, valid in self.blocks:
            for frame_queries in queries.split(1, dim=1):
                yield frame_queries, keys, valid


def _pack(projection, indices):
    # Gather in head-major order so heads and groups collapse into a BMM batch without copying.
    selected = projection.index_select(1, indices.flatten())
    return selected.reshape(-1, indices.size(1), projection.size(-1))


def _unpack(packed, heads):
    return packed.reshape(heads, -1, packed.size(-1))


def _has_nonfinite(tensors):
    # Reduce first so the check does not allocate a mask the size of the projections.
    limits = torch.stack([limit for tensor in tensors for limit in torch.aminmax(tensor)])
    return not limits.isfinite().all().item()


def _weights(query, key, allowed, scale):
    scores = torch.bmm(query, key.transpose(1, 2)).unflatten(0, (-1, allowed.size(0)))
    if scores.dtype in (torch.float16, torch.bfloat16):
        scores = scores.float()
    return _masked_softmax(scores * scale, allowed[None]).flatten(0, 1)


def _isolate_query(query, key, values, allowed, grad_output=None):
    # When a projection overflows, masking operands keeps 0 * NaN out of other prefixes.
    visible = allowed[:, 0, :, None].repeat(query.size(0) // allowed.size(0), 1, 1)
    if grad_output is not None:
        visible = visible & grad_output.ne(0).any(dim=-1, keepdim=True)
    query_visible = visible.any(dim=1, keepdim=True)
    return (query.masked_fill(~query_visible, 0), key.masked_fill(~visible, 0),
            values.masked_fill(~visible, 0), visible, query_visible)


def _attend_block(projections, layout, block, scale, separate_frames):
    query, key, values, allowed = layout.gather(*projections, block)
    if separate_frames:
        query, key, values, _, _ = _isolate_query(query, key, values, allowed)
    return torch.bmm(_weights(query, key, allowed, scale).to(values.dtype), values)


def _write_results(result, projections, layout, scale, separate_frames):
    for block in layout.query_blocks(separate_frames):
        queries, _, _ = block
        update = _attend_block(projections, layout, block, scale, separate_frames)
        result.index_copy_(1, queries.flatten(), _unpack(update, result.size(0)))


def _accumulate_block_gradients(projections, grad_result, gradients, layout, block, scale, separate_frames):
    queries, keys, _ = block
    query, key, values, allowed = layout.gather(*projections, block)
    grad_query, grad_key, grad_values = gradients
    heads = grad_result.size(0)
    grad_output = _pack(grad_result, queries)
    if separate_frames:
        query, key, values, visible, query_visible = _isolate_query(query, key, values, allowed, grad_output)
        grad_output = grad_output.masked_fill(~query_visible, 0)
    probability = _weights(query, key, allowed, scale)
    grad_value = torch.bmm(probability.to(values.dtype).transpose(1, 2), grad_output)
    if separate_frames:
        grad_value.masked_fill_(~visible, 0)
    grad_values.index_add_(1, keys.flatten(), _unpack(grad_value, heads))

    grad_probability = torch.bmm(grad_output, values.transpose(1, 2)).to(probability.dtype)
    average = (probability * grad_probability).sum(dim=-1, keepdim=True)
    grad_scores = ((grad_probability - average) * probability * scale).to(query.dtype)
    grad_query.index_copy_(1, queries.flatten(), _unpack(torch.bmm(grad_scores, key), heads))
    grad_key_block = torch.bmm(grad_scores.transpose(1, 2), query)
    if separate_frames:
        grad_key_block.masked_fill_(~visible, 0)
    grad_key.index_add_(1, keys.flatten(), _unpack(grad_key_block, heads))


class _GroupedHistory(torch.autograd.Function):
    """Recompute packed attention in backward and accumulate directly into node gradients."""

    @staticmethod
    def forward(ctx, query, key, values, layout):
        scale = 1 / math.sqrt(query.size(-1))
        result = torch.zeros_like(values)
        projections = (query, key, values)
        _write_results(result, projections, layout, scale, separate_frames=False)
        separate_frames = layout.frames > 1 and result.numel() > 0 and _has_nonfinite((*projections, result))
        if separate_frames:
            _write_results(result, projections, layout, scale, separate_frames=True)
        ctx.save_for_backward(query, key, values)
        ctx.layout = layout
        ctx.scale = scale
        ctx.separate_frames = separate_frames
        return result

    @staticmethod
    def backward(ctx, grad_result):
        projections = ctx.saved_tensors
        gradients = tuple(torch.zeros_like(x) for x in projections)
        for block in ctx.layout.query_blocks(ctx.separate_frames):
            _accumulate_block_gradients(projections, grad_result, gradients, ctx.layout, block,
                                        ctx.scale, ctx.separate_frames)
        return *gradients, None
