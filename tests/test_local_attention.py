"""Local causal attention against a small dense reference and large sparse graphs."""

from dataclasses import replace
from itertools import product
from math import isnan, sqrt
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from molrelay import atomic, features
from molrelay._training.engine import main as train
from molrelay.atomic import AtomicCausalFlow, AtomicConfig
from molrelay.atomic_flow import atomic_rollout
from molrelay.causal import attend as dense_attention
from molrelay.checkpoint import load_model, restore_recipe
from molrelay.experiment import Experiment


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def small_config(**options):
    return AtomicConfig(width=8, heads=2, condition_layers=2, flow_layers=2,
                        radial_basis=4, **options)


class EdgeFlowAttention:
    """Original 4c8f93f edge attention used as a numerical reference."""

    def __init__(self, spatial_edges, visible_frames, atom_mask, **_):
        target_frames, source_frames = visible_frames.shape
        atoms = atom_mask.size(1)
        target, source = visible_frames.nonzero(as_tuple=True)
        batch, atom = atom_mask.nonzero(as_tuple=True)
        receive = (batch * target_frames + target[:, None]) * atoms + atom
        send = (batch * source_frames + source[:, None]) * atoms + atom
        self.spatial = spatial_edges
        self.historical = receive.flatten(), send.flatten()

    def __call__(self, query, key, scalar, vector, cache, history_query=None):
        batch, heads, tokens, width = query.shape

        def node_heads(projection):
            return projection.transpose(1, 2).flatten(0, 1)

        queries, keys = node_heads(query), node_heads(key)
        values = node_heads(torch.cat((scalar, vector), dim=-1))
        receive, send = self.spatial
        scores = (queries[receive] * keys[send]).sum(-1)

        history_key, history_scalar, history_vector = cache
        history_receive, history_send = self.historical
        history_queries = queries if history_query is None else node_heads(history_query)
        history_scores = (history_queries[history_receive] * node_heads(history_key)[history_send]).sum(-1)
        scores = torch.cat((scores, history_scores)) / sqrt(width)
        receive = torch.cat((receive, history_receive))
        send = torch.cat((send, history_send + len(values)))
        values = torch.cat((values, node_heads(torch.cat((history_scalar, history_vector), dim=-1))))

        shape = (batch * tokens, heads)
        maximum = scores.new_full(shape, -torch.inf)
        maximum.scatter_reduce_(0, receive[:, None].expand_as(scores), scores.detach(), reduce="amax")
        numerator = (scores - maximum[receive]).exp()
        denominator = scores.new_zeros(shape).index_add_(0, receive, numerator)
        weights = (numerator / denominator[receive]).to(values.dtype)
        result = values.new_zeros((*shape, values.size(-1)))
        result.index_add_(0, receive, weights[..., None] * values[send])
        result = result.reshape(batch, tokens, heads, -1).transpose(1, 2)
        return result.split((scalar.size(-1), vector.size(-1)), dim=-1)


_dense_pairs = features.relative_pairs


def dense_pairs_with_constant_self_directions(*args, **kwargs):
    geometry = _dense_pairs(*args, **kwargs)
    receive, send = geometry.edge_index
    # Avoid subtracting large, opposite coordinate gradients from a zero displacement.
    geometry.directions = geometry.directions.masked_fill((receive == send)[:, None], 0)
    return geometry


def dense_neighborhood(run, radius, *, flow):
    """Restrict the legacy dense implementation to the agreed graph."""
    dense_attend = atomic.attend

    def reference(q, s, numbers, masses, mask, h, frames, allowed, anchor, cell=None, pbc=None,
                  *args, **kwargs):
        batch, length, atoms = q.shape[:3]
        with torch.no_grad():
            delta = q[:, :, :, None] - q[:, :, None, :]
            if cell is None:
                counts = (delta.square().sum(-1) < radius**2).long()
            else:
                # The test uses cubic cells and the rollout may leave the primary cell.
                fraction = delta @ torch.linalg.inv(cell)[:, None, None]
                delta = (fraction - fraction.round()) @ cell[:, None, None]
                counts = torch.zeros_like(delta[..., 0], dtype=torch.long)
                for image in product(range(-1, 2), repeat=3):
                    shift = q.new_tensor(image) @ cell
                    counts += (delta.sub(shift[:, None, None, None]).square().sum(-1) < radius**2)

            if flow:
                identity = torch.eye(atoms, device=q.device, dtype=torch.long)
                history = allowed.shape[-1] // atoms - length
                time = identity.repeat(length, history).expand(batch, -1, -1)
                same_frame = torch.eye(length, device=q.device, dtype=torch.long)
                space = counts[:, :, :, None] * same_frame[None, :, None, :, None]
                count = torch.cat((time, space.reshape(batch, length * atoms, -1)), dim=-1)
            else:
                # The source frame supplies both positions for the neighbor test.
                count = counts.transpose(1, 2)[:, None].expand(-1, length, -1, -1, -1)
                count = count.reshape(batch, length * atoms, length * atoms)
            allowed = allowed & (count > 0)
            # A token seen through multiple periodic images contributes once per edge.
            bias = count.clamp_min(1).to(q.dtype).log()[:, None]

        def biased_attention(query, key, value, mask, **options):
            return dense_attend(query, key, value, mask, bias=bias, **options)

        with patch.object(atomic, "attend", side_effect=biased_attention):
            return run(q, s, numbers, masses, mask, h, frames, allowed, anchor, cell, pbc, *args, **kwargs)

    return reference


@pytest.mark.parametrize(("mode", "periodic"), [("dynamic", False), ("same_atom", False), ("fixed", True)])
def test_local_fields_and_gradients_match_dense_neighborhood(mode, periodic):
    torch.manual_seed(14)
    config = small_config(cutoff=1., length_scale=1.5, flow_history_query=mode)
    local = AtomicCausalFlow(replace(config, local_attention=True)).double().train()
    dense = AtomicCausalFlow(replace(config, flow_history_query="fixed" if mode == "fixed" else "dynamic"))
    dense = dense.double().train()
    dense.load_state_dict(local.state_dict())

    track = torch.tensor([[.10, .45, 2.12], [.14, 1.80, .60], [.16, 1.25, 2.20]], dtype=torch.float64)
    clean = torch.stack((track, track.sin() * .11, track.cos() * .07), dim=-1).expand(2, -1, -1, -1).clone()
    clean.requires_grad_()
    noisy = (clean.detach() + .12).requires_grad_()
    clocks = clean.new_tensor([[.12, .5, .85], [.35, .7, .1]])
    numbers = torch.tensor([[8, 6, 1], [8, 0, 1]])
    mask = numbers.ne(0)
    masses = numbers.to(clean.dtype)
    h = clean.new_ones(2)
    cell = (2.5 * torch.eye(3, dtype=clean.dtype)).expand(2, -1, -1) if periodic else None
    pbc = torch.ones(2, 3, dtype=torch.bool) if periodic else None
    molecule = (numbers, masses, mask, h)

    def fields(model):
        cache = model.encode_history(clean, *molecule, cell, pbc)
        prefix = model.predict_prefixes_cached(noisy, clocks, cache)
        last = model.predict_cached(noisy[:, -1], clocks[:, -1], cache)
        return prefix, last

    def rollout(model, history, forecast):
        model.eval()
        return atomic_rollout(model, history, *molecule, forecast, cell=cell, pbc=pbc, steps=2,
                              history_frames=max(3, history.size(1)),
                              generator=torch.Generator().manual_seed(15))["q"]

    radius = config.cutoff * config.length_scale
    rollout_cases = [(clean[:, :1], 2), (clean.repeat(1, 4, 1, 1)[:, :10], 20)]
    with (
        patch.object(dense.condition_encoder, "_run", dense_neighborhood(dense.condition_encoder._run, radius, flow=False)),
        patch.object(dense.flow_encoder, "_run", dense_neighborhood(dense.flow_encoder._run, radius, flow=True)),
        patch.object(features, "relative_pairs", dense_pairs_with_constant_self_directions),
    ):
        expected = fields(dense)
        expected_rollouts = [rollout(dense, *case) for case in rollout_cases]
    with patch.object(atomic, "GroupedFlowAttention", EdgeFlowAttention):
        edge_fields = fields(local)
        edge_rollouts = [rollout(local, *case) for case in rollout_cases]
    local.train()
    actual = fields(local)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(actual, edge_fields, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(actual[0][:, -1], actual[1], rtol=1e-9, atol=1e-10)
    reference_grads = torch.autograd.grad(sum(x.square().sum() for x in expected), (clean, noisy, *dense.parameters()))
    local_inputs = (clean, noisy, *local.parameters())
    edge_grads = torch.autograd.grad(sum(x.square().sum() for x in edge_fields), local_inputs)
    local_grads = torch.autograd.grad(sum(x.square().sum() for x in actual), local_inputs)
    torch.testing.assert_close(local_grads, reference_grads, rtol=1e-8, atol=1e-9)
    torch.testing.assert_close(local_grads, edge_grads, rtol=1e-8, atol=1e-9)

    with torch.no_grad():
        # Move future clean atoms into a different neighborhood and perturb masked coordinates.
        changed = clean.detach().clone()
        changed[:, 1:, 1] += 1.1
        changed[1, :, 1] = 999.
        cache = local.encode_history(changed, *molecule, cell, pbc)
        first = local.predict_prefixes_cached(noisy, clocks, cache)[:, 0]
        torch.testing.assert_close(first, actual[0][:, 0])
        assert not actual[0][1, :, 1].any()
        for case, answer, edge in zip(rollout_cases, expected_rollouts, edge_rollouts):
            coordinates = rollout(local, *case)
            torch.testing.assert_close(coordinates, answer, rtol=1e-9, atol=1e-10)
            torch.testing.assert_close(coordinates, edge, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("slot_budget", [None, 3])
def test_grouped_history_keeps_node_projections_for_backward(monkeypatch, slot_budget):
    from molrelay import _local_history

    monkeypatch.setattr(_local_history, "_MAX_GROUPS", 2)
    torch.manual_seed(21)
    atoms, frames, heads, head_dim = 4, 3, 2, 2
    pairs = torch.tensor([[0, 0, 0, 1, 4, 5, 6, 8, 9, 10],
                          [0, 1, 1, 1, 5, 6, 6, 8, 10, 10]])
    times = torch.arange(frames)
    visible = times[:, None] >= times[None, :]
    count = torch.zeros(1, frames * atoms, frames * atoms, dtype=torch.long)
    for receive, send in pairs.T.tolist():
        count[0, receive::atoms, send] += 1
    q, k, scalar, vector = [torch.randn(1, heads, frames * atoms, dim, dtype=torch.float64, requires_grad=True)
                            for dim in (head_dim, head_dim, head_dim, 3 * head_dim)]
    if slot_budget is not None:
        monkeypatch.setattr(_local_history, "_KV_BLOCK_BYTES", slot_budget * 5 * heads * head_dim * q.element_size())
    expected, _ = dense_attention(q, k, torch.cat((scalar, vector), dim=-1), count > 0,
                                  bias=count.clamp_min(1).double().log()[:, None])
    layout = _local_history.GroupedHistoryAttention(pairs, visible, 1, atoms,
                                                   width=heads * head_dim, element_size=q.element_size())
    assert len(layout.blocks) == (2 if slot_budget is None else 3)
    assert sum(valid.sum().item() for _, _, valid in layout.blocks) == pairs.size(1)
    saved_shapes = []

    def record(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        actual = torch.cat(layout(q, k, scalar, vector), dim=-1)
    # K/V for overlapping prefixes are reconstructed one group block at a time.
    assert saved_shapes == [(heads, atoms * frames, head_dim)] * 2 + [(heads, atoms * frames, 4 * head_dim)]
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    grad_output = torch.randn_like(actual)
    inputs = (q, k, scalar, vector)
    actual_grads = torch.autograd.grad(actual, inputs, grad_output)
    expected_grads = torch.autograd.grad(expected, inputs, grad_output)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("slot_budget", [None, 2])
def test_grouped_flow_matches_edge_attention(monkeypatch, fixed, slot_budget):
    from molrelay import _local_flow

    torch.manual_seed(25)
    batch, atoms, frames, history, heads, head_dim = 2, 4, 3, 4, 2, 2
    mask = torch.tensor([[True, True, True, True], [True, False, False, True]])
    allowed = torch.arange(history) < torch.tensor([0, 2, 4])[:, None]
    # Vary the neighbor count across queries and retain both images of a repeated pair.
    spatial = torch.tensor([[0, 0, 0, 1, 4, 5, 7, 8, 11, 12, 15, 16, 23],
                            [0, 1, 1, 1, 5, 7, 7, 8, 9, 15, 15, 19, 20]])

    def projection(length, dim):
        return torch.randn(batch, heads, length * atoms, dim, dtype=torch.float64, requires_grad=True)

    q, k, scalar, vector = [projection(frames, dim) for dim in (head_dim, head_dim, head_dim, 3 * head_dim)]
    cache = tuple(projection(history, dim) for dim in (head_dim, head_dim, 3 * head_dim))
    history_query = projection(frames, head_dim) if fixed else None
    width = heads * head_dim
    if slot_budget is not None:
        monkeypatch.setattr(_local_flow, "_KV_BLOCK_BYTES", slot_budget * 5 * width * q.element_size())
    layout = _local_flow.GroupedFlowAttention(spatial, allowed, mask, width=width,
                                              heads=heads, element_size=q.element_size())
    saved_shapes = []

    def record(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        actual = layout(q, k, scalar, vector, cache, history_query)
    # The spatial backward saves only node-level projections and temporal scores.
    nodes = batch * frames * atoms
    assert [shape for shape in saved_shapes if shape[0] == heads] == [
        (heads, nodes, head_dim), (heads, nodes, head_dim), (heads, nodes, 4 * head_dim), (heads, nodes, history)]
    assert len(saved_shapes) == 8  # Four spatial tensors and two inputs for each temporal BMM.
    if slot_budget is not None:
        assert all(keys.numel() <= slot_budget or keys.size(0) == 1 for _, keys, _ in layout.blocks)
        assert any(keys.size(1) > slot_budget for _, keys, _ in layout.blocks)

    expected = EdgeFlowAttention(spatial, allowed, mask)(q, k, scalar, vector, cache, history_query)
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    inputs = (q, k, scalar, vector, *cache) + ((history_query,) if fixed else ())
    upstream = tuple(torch.randn_like(part) for part in actual)
    actual_grads = torch.autograd.grad(actual, inputs, upstream)
    expected_grads = torch.autograd.grad(expected, inputs, upstream)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=1e-9, atol=1e-10)


def test_masked_flow_value_cannot_overflow_an_earlier_prefix_gradient():
    from molrelay._local_flow import GroupedFlowAttention

    edges = torch.tensor([[0, 1], [0, 1]])
    visible = torch.tensor([[True, False], [True, True]])
    mask = torch.ones(1, 1, dtype=torch.bool)
    inputs = [torch.ones(1, 1, 2, width) for width in (2, 2, 2, 6, 2, 2, 6)]
    inputs[5][..., 1, :] = 1e30
    inputs[2][..., 0, :] = 2.
    for tensor in inputs:
        tensor.requires_grad_()

    def prefix_gradients(attention):
        scalar, _ = attention(*inputs[:4], inputs[4:])
        return torch.autograd.grad(scalar[..., 0, :].sum() * 1e20, inputs)

    expected = prefix_gradients(EdgeFlowAttention(edges, visible, mask))
    actual = prefix_gradients(GroupedFlowAttention(edges, visible, mask, width=2, heads=1, element_size=4))
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("nonfinite", [torch.nan, torch.inf])
@pytest.mark.parametrize("fixed", [False, True])
def test_nonfinite_future_flow_projections_cannot_affect_an_earlier_prefix(nonfinite, fixed):
    from molrelay._local_flow import GroupedFlowAttention

    torch.manual_seed(27)
    atoms, frames, dim = 3, 2, 2
    first_edges = torch.tensor([[0, 0, 1, 1], [0, 1, 0, 1]])
    edges = torch.cat((first_edges, first_edges + atoms), dim=1)
    visible = torch.ones(frames, frames, dtype=torch.bool).tril()
    mask = torch.tensor([[True, True, False]])
    layout = GroupedFlowAttention(edges, visible, mask, width=dim, heads=1, element_size=4)
    first_frame = GroupedFlowAttention(first_edges, visible[:1, :1], mask, width=dim, heads=1, element_size=4)
    dims = (dim, dim, dim, 3 * dim, dim, dim, 3 * dim) + ((dim,) if fixed else ())
    inputs = [torch.randn(1, 1, frames * atoms, width) for width in dims]
    # Infinite future keys can give finite output at valid queries and still poison backward.
    inputs[-1 if fixed else 0].fill_(-1)
    inputs[4][:, :, atoms:] = nonfinite
    if isnan(nonfinite):
        inputs[5][:, :, atoms:] = torch.nan
        inputs[6][:, :, 2::atoms] = torch.nan

    def run(attention, args):
        return attention(*args[:4], args[4:7], args[7] if fixed else None)

    prefix_inputs = tuple(tensor[:, :, :atoms].clone().requires_grad_() for tensor in inputs)
    expected = run(first_frame, prefix_inputs)
    expected_grads = torch.autograd.grad(sum(part.square().sum() for part in expected), prefix_inputs)
    for tensor in inputs:
        tensor.requires_grad_()
    actual = tuple(part[:, :, :atoms] for part in run(layout, inputs))
    actual_grads = torch.autograd.grad(sum(part.square().sum() for part in actual), inputs)
    assert all(part.isfinite().all() for part in actual)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(tuple(grad[:, :, :atoms] for grad in actual_grads), expected_grads)
    assert all(torch.count_nonzero(grad[:, :, atoms:]) == 0 for grad in actual_grads)


@pytest.mark.parametrize("finite_forward", [False, True])
def test_nonfinite_future_projections_cannot_affect_an_earlier_prefix(finite_forward):
    from molrelay._local_history import GroupedHistoryAttention

    torch.manual_seed(17)
    frame_edges = torch.tensor([[0, 0, 1, 1], [0, 1, 0, 1]])
    edges = torch.cat((frame_edges, frame_edges + 2), dim=1)
    visible = torch.ones(2, 2, dtype=torch.bool).tril()
    layout = GroupedHistoryAttention(edges, visible, 1, 2, width=2, element_size=4)
    first_frame = GroupedHistoryAttention(frame_edges, visible[:1, :1], 1, 2, width=2, element_size=4)
    inputs = tuple(torch.randn(1, 1, 4, dim) for dim in (2, 2, 2, 6))
    if finite_forward:
        inputs[0].fill_(-1)
    prefix_inputs = tuple(tensor[:, :, :2].clone().requires_grad_() for tensor in inputs)
    expected = first_frame(*prefix_inputs)
    expected_grads = torch.autograd.grad(sum(part.square().sum() for part in expected), prefix_inputs)
    if finite_forward:
        # The infinite future keys only produce negative-infinite logits.
        inputs[1][:, :, 2:, 0] = torch.inf
    else:
        for tensor in inputs:
            tensor[:, :, 2:] = torch.nan
    for tensor in inputs:
        tensor.requires_grad_()
    actual = tuple(part[:, :, :2] for part in layout(*inputs))
    actual_grads = torch.autograd.grad(sum(part.square().sum() for part in actual), inputs)

    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(tuple(grad[:, :, :2] for grad in actual_grads), expected_grads)
    assert all(torch.count_nonzero(grad[:, :, 2:]) == 0 for grad in actual_grads)


class NoAllPairs(TorchDispatchMode):
    def __init__(self, atoms):
        self.atoms = atoms

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for value in tree_leaves(result):
            if isinstance(value, torch.Tensor):
                assert sum(size >= self.atoms for size in value.shape) < 2, (func, value.shape)
        return result


@pytest.mark.parametrize("periodic", [False, True])
def test_4096_atoms_use_sparse_geometry_and_attention(periodic, monkeypatch):
    from molrelay import _local_flow

    def dense_path(*args, **kwargs):
        pytest.fail("Local attention reached a dense atom-pair path")

    monkeypatch.setattr(AtomicCausalFlow, "_atom_attention_mask", dense_path)
    for name in ("relative_pairs", "orthorhombic_periodic_edges"):
        monkeypatch.setattr(features, name, dense_path)
    for name in ("attend", "attend_values", "attend_same_atom"):
        monkeypatch.setattr(atomic, name, dense_path)

    def compile_path(*args, **kwargs):
        pytest.fail("Local attention reached torch.compile")

    monkeypatch.setattr(torch, "compile", compile_path)

    atoms = 4096
    x = torch.cartesian_prod(*(torch.arange(16.) for _ in range(3)))[None, None]
    frames = 10
    history = (x + torch.arange(frames).reshape(1, frames, 1, 1) * .03).requires_grad_()
    current = (history.detach() + .06).requires_grad_()
    cell = (16 * torch.eye(3)).unsqueeze(0) if periodic else None
    numbers = torch.ones(1, atoms, dtype=torch.long)
    clocks = torch.full((1, frames), .4)
    config = small_config(cutoff=1.1, local_attention=True)
    model = AtomicCausalFlow(config)
    spatial_counts = []
    flow_layouts = []

    flow_attention = atomic.GroupedFlowAttention

    def record_flow_layout(*args, **kwargs):
        layout = flow_attention(*args, **kwargs)
        flow_layouts.append(layout)
        return layout

    for stack in (model.condition_encoder, model.flow_encoder):
        stack.pairs.register_forward_hook(lambda module, args, output: spatial_counts.append(output[0].edge_index.size(1)))
    with (
        NoAllPairs(atoms),
        patch.object(atomic, "GroupedHistoryAttention", wraps=atomic.GroupedHistoryAttention) as grouped,
        patch.object(atomic, "GroupedFlowAttention", side_effect=record_flow_layout) as flow,
    ):
        cache = model.encode_history(history, numbers, numbers.float(), numbers > 0, torch.ones(1), cell=cell)
        result = model.predict_prefixes_cached(current, clocks, cache)
        result.square().mean().backward()
    edges_per_frame = 7 * atoms if periodic else atoms + 2 * 3 * 15 * 16**2
    assert spatial_counts == [frames * edges_per_frame] * 2
    assert grouped.call_count == flow.call_count == 1
    assert grouped.call_args.args[0].shape == (2, frames * edges_per_frame)
    assert flow.call_args.args[0].shape == (2, frames * edges_per_frame)
    assert flow.call_args.args[1].shape == (frames, frames)
    blocks = flow_layouts[0].blocks
    assert sum(int(allowed[:, :keys.size(1)].sum()) for _, keys, allowed in blocks) == spatial_counts[1]
    assert sum(keys.numel() for _, keys, _ in blocks) <= frames * atoms * 7
    assert all(rows.numel() * config.heads <= _local_flow._MAX_BMM_BATCH for rows, _, _ in blocks)
    assert all(keys.numel() * 5 * config.width * history.element_size() <= _local_flow._KV_BLOCK_BYTES
               for _, keys, _ in blocks)
    assert result.shape == (1, frames, atoms, 3)
    assert result.isfinite().all()
    assert history.grad.isfinite().all() and current.grad.isfinite().all()


@pytest.mark.parametrize("enabled", [False, True])
def test_local_attention_checkpoint_resume(tmp_path, enabled):
    coordinates = np.zeros((1, 5, 2, 3), dtype=np.float32)
    coordinates[..., 1, 0] = .8
    for split in ("train", "validation", "test"):
        np.savez(tmp_path / f"{split}.npz", q=coordinates)
    data = dict(format="geometric_npz", path=".", files={
        split: [f"{split}.npz"] for split in ("train", "validation", "test")})
    settings = dict(data=data, output="run", generation=dict(history_frames=2),
                    network=dict(width=8, heads=2, condition_layers=1, flow_layers=1, radial_basis=4),
                    training=dict(epochs=1, batch_size=2, device="cpu"))
    if enabled:
        settings["network"]["local_attention"] = True
    config = tmp_path / "train.yaml"
    config.write_text(yaml.safe_dump(settings))
    train(Experiment, ["--config", str(config)], restore_recipe=restore_recipe)
    checkpoint = tmp_path / "run" / "last.pt"
    state = torch.load(checkpoint, weights_only=True)
    assert state["recipe"]["network"].get("local_attention") is (True if enabled else None)
    assert load_model(checkpoint, weights="ema")[0].config.local_attention is enabled

    # Restore the saved mode through the public resume entry point.
    settings["network"].pop("local_attention", None)
    if not enabled:
        settings["network"]["local_attention"] = False
    settings["training"]["epochs"] = 2
    config.write_text(yaml.safe_dump(settings))
    train(Experiment, ["--config", str(config), "--resume"], restore_recipe=restore_recipe)
    state = torch.load(checkpoint, weights_only=True)
    assert state["completed_epochs"] == 2
    assert state["recipe"]["network"].get("local_attention") is (True if enabled else None)
