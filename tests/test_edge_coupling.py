"""Directed endpoint coupling, geometric identities and checkpoint boundaries."""
from dataclasses import asdict
import math
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from molrelay._vendor.cartesian import MBI
from molrelay.atomic import AtomicConfig, AtomicCausalFlow
from molrelay.atomic_flow import AtomicFlowConfig, prefix_flow_loss
from molrelay.checkpoint import load_model


class EdgeCouplingTests(unittest.TestCase):
    def test_reverse_edges_can_have_distinct_updates(self):
        torch.manual_seed(32)
        block = MBI(2, 8, nn.SiLU(), 5., False).double()
        vectors = torch.randn(2, 3, 8, dtype=torch.float64)
        indices = torch.tensor([[0, 1], [1, 0]])
        directions = torch.tensor([[0., 0., 1.], [0., 0., -1.]], dtype=torch.float64)
        edges = torch.ones(2, 8, dtype=torch.float64)
        updates = block.edge_update(vectors, indices, directions, edges)
        self.assertGreater(float((updates[0]-updates[1]).abs().max().detach()), 1e-6)

    def test_endpoint_roles_and_channel_fusion_have_hand_computed_values(self):
        block = MBI(1, 2, nn.SiLU(), 5., False).double()
        with torch.no_grad():
            block.receiver_linear.weight.copy_(torch.eye(2, dtype=torch.float64))
            block.sender_linear.weight.copy_(torch.tensor([[0., 1.], [2., 0.]], dtype=torch.float64))
            block.coupling_linear.weight.copy_(torch.tensor([[1., 3.], [2., 4.]], dtype=torch.float64))
            block.f_linear.weight.zero_()
            block.f_linear.bias.fill_(1.)
        vectors = torch.zeros(2, 3, 2, dtype=torch.float64)
        vectors[0, 0, 0], vectors[1, 0, 1] = 1., 1.
        indices = torch.tensor([[0, 1], [1, 0]])
        direction = torch.tensor([[0., 0., 1.], [0., 0., -1.]], dtype=torch.float64)
        expected = torch.tensor([[1., 2.], [6., 8.]], dtype=torch.float64)/(1+math.exp(-1))
        actual = block.edge_update(vectors, indices, direction, torch.ones(2, 2, dtype=torch.float64))
        torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-14)
        vectors[:, 2] += torch.tensor([[7., -11.], [-3., 9.]], dtype=torch.float64)
        parallel_added = block.edge_update(vectors, indices, direction, torch.ones(2, 2, dtype=torch.float64))
        torch.testing.assert_close(parallel_added, expected, atol=1e-14, rtol=1e-14)
        zero = block.edge_update(vectors, indices, torch.zeros_like(direction), torch.ones(2, 2, dtype=torch.float64))
        torch.testing.assert_close(zero, torch.zeros_like(zero), atol=0, rtol=0)

    def test_both_stacks_train_endpoint_maps_and_save_reload_same_field(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        model = AtomicCausalFlow(AtomicConfig(width=16, condition_layers=2, flow_layers=2,
                                            heads=4, radial_basis=4)).double()
        q = torch.randn(1, 4, 3, 3, dtype=torch.float64)*.3
        numbers = torch.tensor([[6, 1, 8]])
        masses = torch.tensor([[12., 1., 16.]], dtype=torch.float64)
        mask, h = numbers > 0, torch.ones(1, dtype=torch.float64)
        flow = AtomicFlowConfig()
        loss, _, _ = prefix_flow_loss(model, dict(q=q, atomic_numbers=numbers, masses=masses, mask=mask, h=h),
                                   3, flow, torch.Generator().manual_seed(2))
        loss.backward()
        for stack in (model.condition_encoder, model.flow_encoder):
            for name in ('receiver_linear', 'sender_linear', 'coupling_linear'):
                grad = getattr(stack.layers[0].spatial, name).weight.grad
                self.assertIsNotNone(grad)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(float(grad.abs().sum()), 1e-14)
        generation = dict(representation='atomic_positions', history_frames=3, stride=1, time_unit='ps')
        model.eval()
        args = (q[:, 3], .4, q[:, :3], numbers, masses, h, mask)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'weights.pt'
            torch.save(dict(runtime_version=1, model=model.state_dict(),
                recipe=dict(network=asdict(model.config), flow=asdict(flow), generation=generation)), path)
            loaded, _, _ = load_model(path)
            torch.testing.assert_close(loaded(*args)['dq_ds'], model(*args)['dq_ds'], atol=0, rtol=0)

    def test_missing_coupling_identity_is_rejected_instead_of_silent_conversion(self):
        model = AtomicCausalFlow(AtomicConfig(width=8, condition_layers=1, flow_layers=1, heads=2, radial_basis=4))
        network = asdict(model.config)
        network.pop('edge_coupling', None)
        generation = dict(representation='atomic_positions', history_frames=3, stride=1, time_unit='ps')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'old.pt'
            torch.save(dict(runtime_version=1, model=model.state_dict(), recipe=dict(network=network,
                       flow=asdict(AtomicFlowConfig()), generation=generation)), path)
            with self.assertRaisesRegex(ValueError, 'edge coupling'):
                load_model(path)


if __name__ == '__main__':
    unittest.main()
