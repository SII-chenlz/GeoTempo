import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch

from molrelay._training.engine import Settings
from molrelay.atomic import AtomicCausalFlow, AtomicConfig
from molrelay.atomic_flow import AtomicFlowConfig, prefix_flow_loss, perturb, source, validate_generation
from molrelay.experiment import Experiment, default_recipe, training_window_frames
from test_training_windows import trajectories


class WindowCapacityTests(unittest.TestCase):
    def test_explicit_window_controls_both_splits_independently_of_history(self):
        self.assertEqual(default_recipe()['generation'].get('window_frames'), 9)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'data.pt'
            trajectories((15, 15), splits=[0, 1]).save(path)
            for length, history in ((2, 8), (8, 8), (10, 4)):
                exp = Experiment(str(path), Settings(), {'generation': dict(window_frames=length, history_frames=history)})
                self.assertEqual([part[0]['q'].shape[0] for part in exp.datasets], [length, length])
                self.assertEqual(exp.recipe()['generation']['history_frames'], history)

    def test_fresh_training_reads_one_more_frame_than_history_capacity(self):
        modes = ({},)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'data.pt'
            trajectories((15, 15), splits=[0, 1]).save(path)
            for history in (1, 4, 8, 10):
                for mode in modes:
                    generation = dict(mode, history_frames=history)
                    exp = Experiment(str(path), Settings(), {'generation': generation})
                    self.assertEqual(exp.generation['window_frames'], history + 1)
                    self.assertEqual([part[0]['q'].shape[0] for part in exp.datasets], [history + 1] * 2)

    def test_legacy_window_and_invalid_training_lengths(self):
        legacy = dict(representation="atomic_positions", history_frames=4, stride=1, time_unit="ps")
        self.assertNotIn('window_frames', legacy)
        self.assertEqual(training_window_frames(legacy), 5)
        for invalid in (1, 0, None, True, 2.5):
            with self.subTest(window_frames=invalid), self.assertRaisesRegex(ValueError, 'window_frames'):
                validate_generation(dict(legacy, window_frames=invalid))

    def test_rolling_serial_loss_and_gradients_match_independent_retained_histories(self):
        torch.manual_seed(59)
        q = torch.randn(2, 5, 3, 3, dtype=torch.float64) * .1
        numbers = torch.tensor([[6, 8, 1], [8, 1, 0]])
        mask = numbers > 0
        batch = dict(q=q, atomic_numbers=numbers, masses=numbers.double().clamp_min(1), mask=mask,
                     h=q.new_tensor([1., 2.]), cell=torch.eye(3).double().repeat(2, 1, 1) * 9,
                     pbc=torch.tensor([[True, False, True], [False, False, False]]))
        cfg = AtomicFlowConfig(reference_scale=.3, history_translation_noise=.1)
        rng = torch.Generator().manual_seed(41)
        clean = perturb(q[:, :-1], cfg, rng, mask=mask)
        refs = source(q[:, :-1], cfg, rng, mask=mask)
        targets = q[:, 1:]
        clocks = torch.rand(targets.shape[:2], dtype=q.dtype, generator=rng)
        noisy = torch.lerp(refs, targets, clocks[..., None, None])
        for history, query in ((2, 'fixed'), (8, 'dynamic'), (1, 'dynamic')):
            with self.subTest(history=history, query=query):
                net = AtomicCausalFlow(AtomicConfig(width=8, heads=2, condition_layers=1, flow_layers=1,
                    radial_basis=4, flow_history_query=query)).double()
                oracle = deepcopy(net)
                with patch.object(net, 'encode_history', wraps=net.encode_history) as encoder, patch.object(
                        net.flow_encoder, '_run', wraps=net.flow_encoder._run) as flow:
                    actual, weight, _ = prefix_flow_loss(net, batch, history, cfg, torch.Generator().manual_seed(41))
                self.assertEqual((encoder.call_count, flow.call_count), (1, 1))
                self.assertEqual(weight, 3 * 4 * int(mask.sum()))
                independent = [oracle(noisy[:, j], clocks[:, j], clean[:, max(0,j+1-history):j+1],
                               numbers, batch['masses'], batch['h'], mask, cell=batch['cell'],
                               pbc=batch['pbc'])['dq_ds'] for j in range(4)]
                error = torch.stack(independent, 1) - (targets - refs)
                expected = error.masked_select(mask[:, None, :, None]).square().mean()
                torch.testing.assert_close(actual, expected)
                actual.backward()
                expected.backward()
                for p, r in zip(net.parameters(), oracle.parameters()):
                    torch.testing.assert_close(p.grad, r.grad, atol=1e-10, rtol=1e-8)
