"""Rotary time encoding and masked attention utilities."""

import math
from contextlib import nullcontext

import torch
from torch.backends.cuda import SDPAParams, can_use_efficient_attention
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def rotate_pairs(x, index):
    dim = x.shape[-1]
    freq = torch.exp(-math.log(10000)*torch.arange(0, dim, 2, device=x.device, dtype=x.dtype)/dim)
    phase = index[:, None, :, None]*freq
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a*phase.cos()-b*phase.sin(), a*phase.sin()+b*phase.cos()), -1).flatten(-2)

def validate_stride(h, t):
    h = torch.as_tensor(h, device=t.device, dtype=t.dtype).expand(t.shape[0])
    if not torch.isfinite(h).all() or (h <= 0).any():
        raise ValueError("physical stride must be finite and positive")
    return h

def _masked_softmax(scores, allowed):
    weights = scores.masked_fill(~allowed, -torch.finfo(scores.dtype).max).softmax(-1)
    weights = weights*allowed
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)


def attend(q, k, v, allowed, bias=None, *, history_query=None, history_tokens=0):
    keys = k.transpose(-1, -2)
    if history_query is None:
        scores = q @ keys
    else:
        history_scores = history_query @ keys[..., :history_tokens]
        current_scores = q @ keys[..., history_tokens:]
        scores = torch.cat((history_scores, current_scores), dim=-1)
    scores = scores / math.sqrt(q.shape[-1])
    if bias is not None:
        scores = scores + bias
    weights = _masked_softmax(scores, allowed[:, None])
    return weights @ v, weights


def attend_same_atom(q, k, scalar, vector, cache, atom_mask, history_allowed):
    """Skip cross-atom history pairs and normalize current and history scores together."""
    atoms = atom_mask.shape[1]
    history_key, history_scalar, history_vector = cache
    q = q.unflatten(-2, (-1, atoms))
    k = k.unflatten(-2, (-1, atoms))
    # Space batches by target frame, while time batches by atom.
    space_scores = q @ k.transpose(-1, -2)
    history_key = history_key.unflatten(-2, (-1, atoms)).transpose(-3, -2)
    time_scores = (q.transpose(-3, -2) @ history_key.transpose(-1, -2)).transpose(-3, -2)
    scores = torch.cat((time_scores, space_scores), dim=-1) / math.sqrt(q.shape[-1])

    space_mask = atom_mask[:, None, :, None] & atom_mask[:, None, None, :]
    time_mask = atom_mask[:, None, :, None] & history_allowed[None, :, None, :]
    allowed = torch.cat((time_mask, space_mask.expand(-1, q.shape[2], -1, -1)), dim=-1)
    time_weights, space_weights = _masked_softmax(scores, allowed[:, None]).split(
        (history_key.shape[-2], atoms), dim=-1)

    current_values = torch.cat((scalar, vector), dim=-1).unflatten(-2, (-1, atoms))
    history_values = torch.cat((history_scalar, history_vector), dim=-1).unflatten(-2, (-1, atoms))
    history_result = (time_weights.transpose(-3, -2) @ history_values.transpose(-3, -2)).transpose(-3, -2)
    result = (history_result + space_weights @ current_values).flatten(2, 3)
    return result.split((scalar.size(-1), vector.size(-1)), dim=-1)


def attend_values(q, k, scalar, vector, allowed):
    """Apply one masked softmax to scalar values and all Cartesian components."""
    values = torch.cat((scalar, vector), dim=-1)
    mask = allowed[:, None]
    kernel = sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION) if q.is_cuda else nullcontext()
    with kernel:
        if q.is_cuda and not can_use_efficient_attention(SDPAParams(q, k, values, mask, 0., False, False)):
            result, _ = attend(q, k, values, allowed)
        else:
            result = F.scaled_dot_product_attention(q, k, values, attn_mask=mask, dropout_p=0.)
    result = result.masked_fill(~mask.any(-1, keepdim=True), 0.)
    return result.split((scalar.size(-1), vector.size(-1)), dim=-1)
