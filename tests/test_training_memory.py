"""Numerical checks for the optional low-memory training paths."""

from collections import Counter
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from molrelay._training.engine import Settings
from molrelay._vendor.cartesian import MBI
from molrelay.atomic import AtomicCausalFlow, AtomicConfig, AtomicLayer
from molrelay.atomic_flow import prefix_flow_loss
from molrelay.causal import attend
from molrelay.periodic import periodic_edges


def test_activation_checkpointing_is_the_only_training_efficiency_switch():
    settings = Settings()
    assert settings.activation_checkpointing is True
    assert replace(settings, activation_checkpointing=False).activation_checkpointing is False
    with pytest.raises(ValueError, match="activation_checkpointing"):
        replace(settings, activation_checkpointing="false")
    for name in ("efficient_attention", "batched_periodic_geometry"):
        assert name not in Settings.__dataclass_fields__


def test_resume_retains_saved_or_legacy_activation_checkpointing():
    assert Settings.from_checkpoint({}).activation_checkpointing is False
    for enabled in (True, False):
        assert Settings.from_checkpoint({"activation_checkpointing": enabled}).activation_checkpointing is enabled


def test_shared_softmax_preserves_values_and_gradients():
    from molrelay.causal import attend_values

    rng = torch.Generator().manual_seed(4)
    dimensions = ((2, 2, 4, 8), (2, 2, 8, 8), (2, 2, 8, 8), (2, 2, 8, 24))
    query, key, value, vector = (
        torch.randn(shape, generator=rng, dtype=torch.float64).requires_grad_() for shape in dimensions
    )
    frame = torch.arange(2).repeat_interleave(2)
    allowed = torch.cat((frame[:, None] >= frame, frame[:, None] == frame), dim=1)
    allowed = allowed.expand(2, -1, -1).clone()
    allowed[0, 2] = False
    allowed[1, :, 1] = False
    scalar_base, weights = attend(query, key, value, allowed)
    scalar, vectors = attend_values(query, key, value, vector, allowed)
    vectors_base = weights @ vector
    assert not scalar[0, :, 2].any()
    assert not vectors[0, :, 2].any()
    torch.testing.assert_close(scalar, scalar_base)
    torch.testing.assert_close(vectors, vectors_base)
    inputs = (query, key, value, vector)
    expected = torch.autograd.grad(scalar_base.square().sum() + vectors_base.square().sum(), inputs)
    actual = torch.autograd.grad(scalar.square().sum() + vectors.square().sum(), inputs)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("query_mode", ["dynamic", "fixed"])
def test_spatial_recomputation_preserves_prefix_loss_and_parameter_gradients(query_mode):
    torch.manual_seed(5)
    network = AtomicConfig(width=16, heads=2, condition_layers=2, flow_layers=2,
                           radial_basis=8, flow_history_query=query_mode)
    baseline = AtomicCausalFlow(network).double()
    optimized = AtomicCausalFlow(network, activation_checkpointing=True).double()
    optimized.load_state_dict(baseline.state_dict())
    numbers = torch.tensor([[3, 16], [3, 0]])
    batch = dict(q=torch.rand(2, 4, 2, 3, dtype=torch.float64), atomic_numbers=numbers,
                 masses=numbers.double(), mask=numbers > 0, h=torch.ones(2))

    def loss_and_grads(model):
        loss, _, _ = prefix_flow_loss(model, batch, 3, generator=torch.Generator().manual_seed(12))
        loss.backward()
        return loss, [p.grad for p in model.parameters()]

    loss, grads = loss_and_grads(baseline)
    calls = Counter()

    def count(forward):
        def counted(module, *args, **kwargs):
            calls[module] += 1
            return forward(module, *args, **kwargs)
        return counted

    with patch.object(AtomicLayer, "forward", count(AtomicLayer.forward)), \
            patch.object(MBI, "forward", count(MBI.forward)):
        actual_loss, actual_grads = loss_and_grads(optimized)
    for layer in (*optimized.condition_encoder.layers, *optimized.flow_encoder.layers):
        assert calls[layer] == 1
        assert calls[layer.spatial] == 2
    torch.testing.assert_close(actual_loss, loss)
    for a, b in zip(actual_grads, grads):
        torch.testing.assert_close(a, b)


def test_batched_minimum_image_preserves_strict_cutoff_self_edges_and_padding():
    from molrelay.periodic import orthorhombic_periodic_edges

    cell = torch.diag(torch.tensor([12.0, 14.0, 3.0], dtype=torch.float64))
    pbc = torch.tensor([True, True, False])
    q = torch.tensor([[[0.0, 0, 0], [11.5, 0, 0], [5.0, 0, 0], [0.0, 0, 7.0]],
                      [[-12.0, 0, 0], [11.5, 0, 0], [10.0, 13.0, 0], [0.0, 0, 0]]],
                     dtype=torch.float64)
    mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
    edge_index, shifts = orthorhombic_periodic_edges(q, mask, cell.diagonal(), pbc, 5.0)

    def edge_tuples(edges, shifts):
        return sorted(zip(*edges.tolist(), *shifts.T.tolist()))

    expected = []
    for frame, (positions, valid) in enumerate(zip(q, mask)):
        i, j, shift = periodic_edges(positions, valid.nonzero().flatten(), cell, pbc, 5.0, self_interaction=True)
        expected.extend(edge_tuples(torch.stack((i, j)) + q.size(1) * frame, shift))
    assert edge_tuples(edge_index, shifts) == sorted(expected)


def test_nonperiodic_cutoff_prunes_edge_features_and_respects_padding():
    from molrelay.features import PairInteraction

    q = torch.tensor([[[0., 0, 0], [1., 0, 0], [4., 0, 0], [1.5, 0, 0]],
                      [[0., 0, 0], [1., 0, 0], [4., 0, 0], [1.5, 0, 0]]])
    mask = torch.tensor([[True, True, True, True], [True, False, False, True]])
    pairs = PairInteraction(8, 4, 1.5)
    with patch.object(pairs.radial, "forward", wraps=pairs.radial.forward) as radial:
        geometry, edges, _ = pairs(q, mask=mask)
    expected = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 3), (2, 2),
                (3, 1), (3, 3), (4, 4), (7, 7)]
    assert geometry.edge_index.T.tolist() == [list(pair) for pair in expected]
    assert edges.shape == (len(expected), 8)
    assert radial.call_args.args[0].shape == (len(expected),)
    assert (geometry.distances < 1.5).all()


def test_nonperiodic_sparse_pairs_preserve_prefix_loss_and_gradients():
    from molrelay import features

    torch.manual_seed(21)
    network = AtomicConfig(width=16, heads=2, condition_layers=2, flow_layers=2, radial_basis=8, cutoff=1.5)
    model = AtomicCausalFlow(network, activation_checkpointing=True).double()
    ref = torch.tensor([[0., 0, 0], [.6, .1, 0], [3.9, 0, 0], [8., 0, 0]], dtype=torch.float64)
    q = (ref + torch.randn(2, 3, 4, 3, dtype=torch.float64)*.05).requires_grad_()
    numbers = torch.tensor([[6, 1, 8, 1], [6, 1, 0, 1]])
    batch = dict(q=q, atomic_numbers=numbers, masses=numbers.double(), mask=numbers > 0, h=q.new_ones(2))
    inputs = (q, *(param for param in model.parameters() if param.requires_grad))

    def evaluate():
        loss, _, _ = prefix_flow_loss(model, batch, 2, generator=torch.Generator().manual_seed(13))
        return loss, torch.autograd.grad(loss, inputs, allow_unused=True)

    actual_loss, actual_gradients = evaluate()
    relative_pairs = features.relative_pairs

    def dense_pairs(positions, mask=None, **kwargs):
        return relative_pairs(positions, mask)

    with patch.object(features, "relative_pairs", dense_pairs):
        expected_loss, expected_gradients = evaluate()
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-10, atol=1e-12)
    for actual, expected in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)
