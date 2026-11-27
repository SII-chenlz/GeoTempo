import unittest
from unittest.mock import patch

import torch

from molrelay.atomic import AtomicCausalFlow, AtomicConfig
from molrelay.atomic_flow import AtomicFlowConfig, atomic_rollout, prefix_flow_loss


class UnwrappedFlowTests(unittest.TestCase):
    def setUp(self):
        self.model = AtomicCausalFlow(AtomicConfig(width=8, heads=2, condition_layers=1,
                                                   flow_layers=1, radial_basis=4)).double().eval()
        self.initial = torch.tensor([[[[9.5, 1., 1.], [1.0, 2., 2.]]]], dtype=torch.float64)
        self.velocity = self.initial.new_tensor([[[[6.5, 0., 0.], [-7., 0., 0.]]]])
        self.z = torch.ones(1, 2, dtype=torch.long)
        self.cell = 10 * torch.eye(3, dtype=torch.float64)[None]
        self.pbc = torch.tensor([[True, False, False]])
        self.h = self.initial.new_ones(1)
        self.flow = AtomicFlowConfig(reference_scale=1e-12, history_translation_noise=0.)

    def known_field(self, module, args, result):
        return self.velocity.expand_as(result)

    def test_cfm_interpolates_and_supervises_unwrapped_motion(self):
        trajectory = torch.cat([self.initial + i*self.velocity for i in range(3)], dim=1)
        batch = dict(q=trajectory, atomic_numbers=self.z, masses=self.z.double(),
                     mask=self.z.bool(), h=self.h, cell=self.cell, pbc=self.pbc)
        with self.model.readout.register_forward_hook(self.known_field), \
             patch.object(self.model, 'predict_prefixes_cached', wraps=self.model.predict_prefixes_cached) as field:
            loss, _, _ = prefix_flow_loss(self.model, batch, 2, self.flow,
                                          torch.Generator().manual_seed(101))
        points, times, _ = field.call_args.args
        expected = trajectory[:, :-1] + times[..., None, None]*self.velocity
        torch.testing.assert_close(points, expected, atol=5e-12, rtol=0)
        self.assertLess(loss.item(), 1e-22)

    def test_midpoint_and_rolling_history_preserve_image_crossings(self):
        frames = 12
        with self.model.readout.register_forward_hook(self.known_field), \
             patch.object(self.model, 'encode_history', wraps=self.model.encode_history) as encode, \
             patch.object(self.model, 'predict_cached', wraps=self.model.predict_cached) as field:
            result = atomic_rollout(self.model, self.initial, self.z, self.z.double(), self.z.bool(),
                                    self.h, frames, config=self.flow, history_frames=8, steps=1,
                                    method='midpoint', cell=self.cell, pbc=self.pbc,
                                    generator=torch.Generator().manual_seed(6))
        expected = torch.cat([self.initial + i*self.velocity for i in range(frames + 1)], dim=1)
        torch.testing.assert_close(result['q'], expected[:, 1:], atol=3e-11, rtol=0)
        self.assertEqual((result['history_encodes'], result['nfe']), (frames, 2*frames))
        for i, call in enumerate(encode.call_args_list):
            torch.testing.assert_close(call.args[0], expected[:, max(0, i-7):i+1], atol=3e-11, rtol=0)
        for i, call in enumerate(field.call_args_list):
            point = self.initial[:, 0] + (i/2)*self.velocity[:, 0]
            torch.testing.assert_close(call.args[0], point, atol=3e-11, rtol=0)
