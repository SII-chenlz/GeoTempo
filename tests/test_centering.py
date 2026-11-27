"""Masked translation removal across reference, field and checkpoint boundaries."""

from dataclasses import asdict
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from molrelay.atomic import AtomicConfig, AtomicCausalFlow
from molrelay.atomic_flow import AtomicFlowConfig, prefix_flow_loss, atomic_rollout, perturb, source
from molrelay.checkpoint import load_model
from molrelay.inference import main
from inference_helpers import read_xyz
from molrelay.experiment import Experiment
from molrelay._training.engine import Settings, fit


torch.set_num_threads(1)


class CenteringTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.network = AtomicConfig(width=16, condition_layers=1, flow_layers=2, heads=4, radial_basis=4)
        self.mask = torch.tensor([[True, True, True], [True, True, False]])
        self.q = torch.randn(2, 5, 3, 3, dtype=torch.float64)+8
        self.q[1, :, 2] = 1000
        self.z = torch.tensor([[6, 1, 8], [8, 1, 0]])
        self.masses = torch.tensor([[12., 1., 16.], [16., 1., 0.]], dtype=torch.float64)
        self.h = torch.ones(2, dtype=torch.float64)

    def assert_centered(self, q):
        valid = self.mask.reshape(2, *([1]*(q.ndim-3)), 3, 1)
        torch.testing.assert_close(torch.where(valid, q, 0).sum(-2),
                                   torch.zeros_like(q[..., 0, :]), atol=2e-12, rtol=0)

    def test_reference_and_history_remove_translation_without_changing_relative_noise(self):
        flow = AtomicFlowConfig(centering='geometric_per_frame')
        for fn in (source, perturb):
            expected = fn(self.q, AtomicFlowConfig(), torch.Generator().manual_seed(8))
            actual = fn(self.q, flow, torch.Generator().manual_seed(8), mask=self.mask)
            self.assert_centered(actual)
            torch.testing.assert_close(actual[:, :, 0]-actual[:, :, 1],
                                       expected[:, :, 0]-expected[:, :, 1], atol=2e-12, rtol=0)
            torch.testing.assert_close(actual[1, :, 2], torch.zeros_like(actual[1, :, 2]))
            altered = self.q.clone(); altered[1, :, 2] = -1e9
            repeated = fn(altered, flow, torch.Generator().manual_seed(8), mask=self.mask)
            torch.testing.assert_close(repeated, actual, atol=0, rtol=0)

    def test_reference_has_projected_unit_gaussian_covariance_and_single_atom_limit(self):
        flow = AtomicFlowConfig(centering='geometric_per_frame')
        anchor = torch.zeros(8000, 3, 3, dtype=torch.float64)
        samples = source(anchor, flow, torch.Generator().manual_seed(14))
        values = samples.transpose(1, 2).reshape(-1, 3)
        covariance = values.T@values/len(values)
        expected = torch.tensor([[2., -1., -1.], [-1., 2., -1.], [-1., -1., 2.]], dtype=torch.float64)/3
        torch.testing.assert_close(covariance, expected, atol=.025, rtol=0)
        for fn in (source, perturb):
            actual = fn(torch.ones(2, 4, 1, 3), flow)
            torch.testing.assert_close(actual, torch.zeros_like(actual), atol=0, rtol=0)

    def test_field_is_centered_equivariant_and_has_finite_training_gradients(self):
        flow = AtomicFlowConfig(centering='geometric_per_frame')
        model = AtomicCausalFlow(self.network, centering=flow.centering).double().eval()
        call = lambda q, hist: model(q, .4, hist, self.z, self.masses, self.h, self.mask)['dq_ds']
        expected = call(self.q[:, 3], self.q[:, :3])
        self.assert_centered(expected)
        rotation, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
        rotation[:, 0] *= -1
        torch.testing.assert_close(call(self.q[:, 3]@rotation, self.q[:, :3]@rotation),
                                   expected@rotation, atol=1e-9, rtol=1e-9)
        torch.testing.assert_close(call(self.q[:, 3]+17, self.q[:, :3]+17), expected, atol=1e-9, rtol=1e-9)
        offsets = self.q.new_tensor([[[[5., 0, 0]], [[0., -8, 0]], [[0., 0, 12.]]]])
        torch.testing.assert_close(call(self.q[:, 3]-4, self.q[:, :3]+offsets), expected, atol=1e-9, rtol=1e-9)
        order = [2, 0, 1]
        permuted = model(self.q[:, 3, order], .4, self.q[:, :3, order], self.z[:, order],
                         self.masses[:, order], self.h, self.mask[:, order])['dq_ds']
        torch.testing.assert_close(permuted, expected[:, order], atol=1e-9, rtol=1e-9)
        frames = 4
        model.zero_grad(set_to_none=True)
        batch = dict(q=self.q[:, :frames], atomic_numbers=self.z, masses=self.masses, mask=self.mask, h=self.h)
        loss, _, _ = prefix_flow_loss(model, batch, 3, flow, torch.Generator().manual_seed(12))
        shifts = torch.arange(frames, dtype=self.q.dtype)[None, :, None, None]*self.q.new_tensor([3., -7., 11.])
        translated = {**batch, 'q': batch['q']+shifts}
        same, _, _ = prefix_flow_loss(model, translated, 3, flow, torch.Generator().manual_seed(12))
        torch.testing.assert_close(same, loss, atol=1e-9, rtol=1e-9)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        model = model.float()
        field = model(self.q[:, 3].float(), .4, self.q[:, :3].float(), self.z,
                      self.masses.float(), self.h.float(), self.mask)['dq_ds']
        torch.testing.assert_close(field.sum(-2), torch.zeros(2, 3), atol=1e-6, rtol=0)
        field.square().sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_rollouts_stay_centered_with_and_without_cache(self):
        flow = AtomicFlowConfig(centering='geometric_per_frame', reference_scale=.1)
        model = AtomicCausalFlow(self.network, centering=flow.centering).double().eval()
        frames, capacity, steps = 5, 3, 3
        field = model.predict_cached
        for method in ('euler', 'midpoint'):
            outputs, field_traces = [], []
            for cache in (True, False):
                trace = []

                def record(q, clocks, encoded):
                    direction = field(q, clocks, encoded)
                    trace.append(direction)
                    return direction

                with patch.object(model, "predict_cached", side_effect=record):
                    result = atomic_rollout(model, self.q[:, :1], self.z, self.masses, self.mask, self.h,
                        frames, config=flow, steps=steps, method=method, history_frames=capacity,
                        use_cache=cache, generator=torch.Generator().manual_seed(6))
                self.assert_centered(result['q'])
                self.assert_centered(result['history'])
                evaluations = frames * steps * (2 if method == 'midpoint' else 1)
                self.assertEqual(result['nfe'], evaluations)
                self.assertEqual(result['history_encodes'], frames if cache else evaluations)
                outputs.append(result['q'])
                field_traces.append(trace)
            torch.testing.assert_close(*outputs, atol=1e-9, rtol=1e-9)
            torch.testing.assert_close(*field_traces, atol=1e-9, rtol=1e-9)

    def test_each_midpoint_evaluation_projects_an_equivariant_field(self):
        flow = AtomicFlowConfig(centering="geometric_per_frame")
        model = AtomicCausalFlow(self.network, centering=flow.centering).double().eval()
        field = model.predict_cached
        rotation, _ = torch.linalg.qr(torch.randn(3, 3, dtype=self.q.dtype))
        molecule = (self.z, self.masses, self.mask, self.h)

        encode = model.encode_history
        rotated = None

        def encode_pair(q, *args, **kwargs):
            nonlocal rotated
            rotated = encode(q @ rotation + 3, *args, **kwargs)
            return encode(q, *args, **kwargs)

        def checked(q, clocks, cache):
            direction = field(q, clocks, cache)
            self.assert_centered(q)
            self.assert_centered(direction)
            torch.testing.assert_close(field(q @ rotation + 3, clocks, rotated),
                                       direction @ rotation, atol=1e-8, rtol=1e-8)
            return direction

        with patch.object(model, "encode_history", side_effect=encode_pair), patch.object(
                model, "predict_cached", side_effect=checked) as calls:
            result = atomic_rollout(model, self.q[:, :1], *molecule, frames=5, config=flow,
                                    history_frames=4, steps=4, method="midpoint")
        self.assertEqual(calls.call_count, result["nfe"])
        self.assertEqual(calls.call_count, 5 * 4 * 2)

    def test_training_and_sampling_reject_a_different_centering_policy(self):
        model = AtomicCausalFlow(self.network).double().eval()
        flow = AtomicFlowConfig(centering='geometric_per_frame')
        batch = dict(q=self.q[:, :4], atomic_numbers=self.z, masses=self.masses, mask=self.mask, h=self.h)
        with self.assertRaisesRegex(ValueError, 'centering'):
            prefix_flow_loss(model, batch, 3, flow)
        with self.assertRaisesRegex(ValueError, 'centering'):
            atomic_rollout(model, self.q[:, :1], self.z, self.masses, self.mask, self.h, 1, config=flow)
        with self.assertRaises(ValueError):
            AtomicFlowConfig(centering='mass_weighted')

    def test_checkpoint_retains_explicit_centering_policy(self):
        generation = dict(representation='atomic_positions', history_frames=4, stride=1, time_unit='ps')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'weights.pt'
            for policy in ('none', 'geometric_per_frame'):
                original = AtomicCausalFlow(self.network, centering=policy).double().eval()
                flow = asdict(AtomicFlowConfig(centering=policy))
                torch.save(dict(runtime_version=1, model=original.state_dict(),
                                recipe=dict(network=asdict(self.network), flow=flow, generation=generation)), path)
                loaded, restored, _ = load_model(path)
                self.assertEqual(restored.centering, policy)
                self.assertEqual(loaded.centering, policy)
                args = (self.q[:, 3], .3, self.q[:, :3], self.z, self.masses, self.h, self.mask)
                torch.testing.assert_close(loaded(*args)['dq_ds'], original(*args)['dq_ds'], atol=0, rtol=0)

    def test_experiment_recipe_records_complete_current_flow(self):
        values = dict(q=torch.randn(3, 7, 3, 3), times=torch.arange(7.).expand(3, -1),
                      atomic_numbers=torch.tensor([6, 1, 8]), masses=torch.tensor([12., 1., 16.]),
                      mask=torch.ones(3, dtype=torch.bool), group_ids=torch.arange(3), splits=torch.arange(3),
                      metadata=dict(representation='cartesian_positions', centering='geometric_per_frame',
                                    units=dict(length='angstrom', time='ps', mass='u')))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'data.pt'; torch.save(values, path)
            current = Experiment(str(path), Settings(), dict(network=asdict(self.network), generation=dict(history_frames=4)))
            plain = current.recipe()
            self.assertEqual(plain['flow'], asdict(AtomicFlowConfig()))
            self.assertEqual(Experiment(str(path), Settings(), plain).recipe(), plain)
            centered = Experiment(str(path), Settings(), {**plain, 'flow': {**plain['flow'], 'centering': 'geometric_per_frame'}})
            self.assertEqual(centered.model.centering, 'geometric_per_frame')
            self.assertEqual(centered.recipe()['flow']['centering'], 'geometric_per_frame')
            self.assertNotEqual(centered.recipe(), plain)
            with self.assertRaisesRegex(ValueError, 'recipe differ'):
                fit(centered, Path(directory)/'resume', Settings(), checkpoint={'recipe': plain}, dry_run=True)

    def test_cli_restores_centering_in_generated_coordinates(self):
        import yaml
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            root = Path(directory)
            data = root/'data.pt'
            torch.save(dict(q=torch.randn(3, 6, 3, 3)+8, times=torch.arange(6.).expand(3, -1),
                atomic_numbers=torch.tensor([6, 1, 8]), masses=torch.tensor([12., 1., 16.]),
                mask=torch.ones(3, dtype=torch.bool), group_ids=torch.arange(3), splits=torch.arange(3),
                metadata=dict(representation='cartesian_positions', units=dict(length='angstrom', time='ps', mass='u'))), data)
            experiment = Experiment(str(data), Settings(), dict(network=asdict(self.network),
                                    generation=dict(history_frames=4), flow=dict(centering='geometric_per_frame')))
            checkpoint = root/'weights.pt'
            torch.save(dict(runtime_version=1, recipe=experiment.recipe(), model=experiment.model.state_dict()), checkpoint)
            config = root/'inference.yaml'
            config.write_text(yaml.safe_dump(dict(checkpoint=str(checkpoint), data=str(data), output=str(root/'samples.xyz'),
                                                  sampling=dict(split='test',frames=2, steps=7, method='midpoint'))))
            main(['--config', str(config)])
            result = read_xyz(root/'samples.xyz')
            self.assertEqual(len(result), 2)
            for _, coordinates in result:
                torch.testing.assert_close(torch.from_numpy(coordinates).sum(0), torch.zeros(3,dtype=torch.float64), atol=1e-6, rtol=0)



if __name__ == '__main__':
    unittest.main()
