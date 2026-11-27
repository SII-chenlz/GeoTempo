from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
import tempfile
import unittest

import torch

from molrelay import local_geometry as geometry
from molrelay.atomic_flow import AtomicFlowConfig, prefix_flow_loss
from test_training_windows import trajectories


class LocalGeometryTests(unittest.TestCase):
    def radius_pairs(self, *args, **kwargs):
        self.assertTrue(hasattr(geometry, 'target_radius_pairs'), 'target-radius selection is not implemented')
        return geometry.target_radius_pairs(*args, **kwargs)

    def test_target_pairs_are_strict_unique_per_frame_and_exclude_padding(self):
        target = torch.tensor([[[[0., 0, 0], [1, 0, 0], [3.5, 0, 0], [0, 0, 0]],
                                 [[0., 0, 0], [4, 0, 0], [10, 0, 0], [0, 0, 0]]]])
        mask = torch.tensor([[True, True, True, False]])
        pairs = self.radius_pairs(target, mask, 3.5)
        self.assertEqual(sorted(pairs.tolist()), [[0, 0, 0, 1], [0, 0, 1, 2]])

    def test_gate_mask_normalization_and_gradient_have_hand_computed_values(self):
        target = torch.tensor([[[[0., 0, 0], [1, 0, 0], [100, 0, 0]],
                                 [[0., 0, 0], [1, 0, 0], [100, 0, 0]]]], dtype=torch.float64)
        pred = target.clone()
        pred[0, 0, 1, 0], pred[0, 1, 1, 0] = 2, 4
        pred.requires_grad_()
        atoms = torch.tensor([[True, True, False]])
        s = torch.tensor([[.5, .75]])
        loss = geometry.local_distance_loss(pred, target, s, atoms, .5, 1., 1.5)
        self.assertEqual(float(loss.detach()), 4.5)
        loss.backward()
        self.assertEqual(float(pred.grad[0, 0].abs().sum()), 0.)
        self.assertEqual(float(pred.grad[0, 1, 1, 0]), 3.)
        self.assertEqual(float(pred.grad[..., 2, :].abs().sum()), 0.)
        scaled = geometry.local_distance_loss(pred.detach()*3, target*3, s, atoms, .5, 3., 4.5)
        self.assertEqual(float(scaled), 4.5)
        rotation = torch.tensor([[0., -1, 0], [1, 0, 0], [0, 0, 1]], dtype=target.dtype)
        transformed = geometry.local_distance_loss(pred.detach()@rotation+9, target@rotation-3, s, atoms, .5, 1., 1.5)
        torch.testing.assert_close(transformed, loss.detach())

    def test_selection_uses_target_even_when_predicted_neighbors_change(self):
        target = torch.tensor([[[[0., 0, 0], [1, 0, 0], [10, 0, 0]]]])
        pred = torch.tensor([[[[0., 0, 0], [5, 0, 0], [5.1, 0, 0]]]], requires_grad=True)
        loss = geometry.local_distance_loss(pred, target, torch.ones(1, 1), torch.ones(1, 3, dtype=torch.bool), .5, 1., 1.5)
        self.assertEqual(float(loss.detach()), 16.)
        loss.backward()
        self.assertEqual(float(pred.grad[0, 0, 2].abs().sum()), 0.)
        self.assertEqual(float(pred.grad[0, 0, 1, 0]), 8.)

    def test_empty_neighborhood_and_all_closed_gate_return_differentiable_zero(self):
        pred = torch.randn(2, 3, 2, 3, requires_grad=True)
        target = torch.zeros_like(pred)
        target[..., 1, 0] = 5
        atoms = torch.ones(2, 2, dtype=torch.bool)
        for cutoff, s in ((3.5, torch.ones(2, 3)), (6., torch.zeros(2, 3))):
            loss = geometry.local_distance_loss(pred, target, s, atoms, .5, 1., cutoff)
            self.assertEqual(float(loss.detach()), 0.)
            gradient = torch.autograd.grad(loss, pred)[0]
            self.assertEqual(float(gradient.abs().sum()), 0.)

    def test_variable_size_batch_retains_main_objective_atom_weights(self):
        target = torch.tensor([[[[0., 0, 0], [1, 0, 0], [10, 0, 0]]]]).expand(2, -1, -1, -1).clone()
        pred = target.clone()
        pred[0, 0, 1, 0], pred[1, 0, 1, 0] = 2, 3
        loss = geometry.local_distance_loss(pred, target, torch.ones(2, 1),
            torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.bool), .5, 1., 1.5)
        self.assertAlmostEqual(float(loss), 2.8, places=6)

    def test_large_sparse_frame_avoids_quadratic_pair_storage(self):
        target = torch.zeros(1, 1, 20000, 3)
        target[0, 0, :, 0] = torch.arange(20000)*4
        pairs = self.radius_pairs(target, torch.ones(1, 20000, dtype=torch.bool), 3.5)
        self.assertEqual(tuple(pairs.shape), (0, 4))

    def test_periodic_neighbors_loss_and_gradients_in_mixed_cells(self):
        cells = torch.tensor([[[8., 0, 0], [0, 10, 0], [0, 0, 12]],
                              [[8., 0, 0], [3, 8, 0], [0, 0, 10]]], dtype=torch.float64)
        pbc = torch.tensor([[True, False, False], [True, True, False]])
        target = torch.tensor([[[[0., 0, 0], [7.75, 0, 0], [0, 9.75, 0], [0, 0, 0]]],
                               [[[0., 0, 0], [19, 7.75, 0], [0, 0, 9.75], [0, 0, 0]]]], dtype=torch.float64)
        atoms = torch.tensor([[True, True, True, False]]).expand(2, -1)
        pairs = self.radius_pairs(target, atoms, 1., cell=cells, pbc=pbc)
        self.assertEqual(sorted(pairs.tolist()), [[0, 0, 0, 1], [1, 0, 0, 1]])
        pred = target.clone()
        pred[0, 0, 1] = torch.tensor([8.5, 0, 0])
        pred[1, 0, 1] = torch.tensor([19, 7.25, 0])
        pred.requires_grad_()
        loss = geometry.local_distance_loss(pred, target, torch.ones(2, 1), atoms, .5, 1., 1., cell=cells, pbc=pbc)
        self.assertAlmostEqual(loss.item(), (.25**2 + .5**2)/2)
        loss.backward()
        expected = torch.zeros_like(pred)
        expected[0, 0, 1, 0], expected[1, 0, 1, 1] = .25, -.5
        expected[:, :, 0] = -expected[:, :, 1]
        torch.testing.assert_close(pred.grad, expected)

    def test_periodic_corner_pair_and_strict_cutoff(self):
        cell = torch.eye(3, dtype=torch.float64)*8
        target = torch.tensor([[[[0., 0, 0], [7.75, 7.75, 7.75], [7, 0, 0]]]], dtype=cell.dtype)
        mask = torch.ones(1, 3, dtype=torch.bool)
        self.assertEqual(sorted(self.radius_pairs(target, mask, 1., cell=cell).tolist()),
                         [[0, 0, 0, 1], [0, 0, 1, 2]])
        self.assertEqual(len(self.radius_pairs(target, mask, 4., cell=cell)), 3)

    def test_local_uses_all_target_images_and_their_original_offsets(self):
        cell = torch.eye(3, dtype=torch.float64) * 4
        target = cell.new_zeros(1, 1, 3, 3)
        target[0, 0, 2, 0] = 1
        mask = torch.tensor([[True, False, True]])
        flags = torch.tensor([True, False, False])
        pred = target.clone()
        pred[0, 0, 2, 0] = 5
        pred.requires_grad_()
        # Target distances 1 and 3, prediction distances 5 and 1 on the same two edges.
        pairs = self.radius_pairs(target, mask, 4.5, cell=cell, pbc=flags)
        self.assertEqual(pairs.tolist(), [[0, 0, 0, 2]] * 2)
        loss = geometry.local_distance_loss(pred, target, cell.new_ones(1, 1), mask, .5, 1., 4.5,
                                            cell=cell, pbc=flags)
        self.assertAlmostEqual(loss.item(), 10.)
        loss.backward()
        torch.testing.assert_close(pred.grad[0, 0, :, 0], cell.new_tensor([-2., 0., 2.]))

    def test_periodic_training_and_validation_include_local_geometry(self):
        from molrelay.experiment import Experiment
        from molrelay._training.engine import Settings, fit
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = trajectories((4, 4), splits=[0, 1])
            data.values['q'].zero_()
            data.values['q'][:, :, 1, 0] = 11.75
            data.values.update(cell=torch.eye(3)*12, pbc=torch.tensor([True, True, False]))
            data.values['metadata'].update(periodic=True, unwrapped=True)
            data.save(root/'data.pt')
            settings = Settings(epochs=1, batch_size=2, device='cpu')
            recipe = dict(network=dict(width=8, condition_layers=1, flow_layers=1, heads=2, radial_basis=4),
                          flow=dict(local_distance_weight=.5, local_distance_cutoff=1., local_distance_min_time=0.),
                          generation=dict(history_frames=2))
            experiment = Experiment(str(root/'data.pt'), settings, recipe)
            with redirect_stdout(io.StringIO()):
                fit(experiment, root/'run', settings)
            row = torch.load(root/'run/best.pt', weights_only=True)['metrics']
            for stage in ('train_components', 'validation_components', 'ema_validation_components'):
                parts = row[stage]
                self.assertGreater(parts['local_distance_loss'], 0.)
                self.assertAlmostEqual(parts['total_loss'], parts['fm_loss']+.5*parts['local_distance_loss'], places=5)

    def test_endpoint_auxiliary_uses_one_network_call_and_preserves_fm(self):
        config = AtomicFlowConfig(local_distance_weight=.5, local_distance_min_time=0., local_distance_cutoff=3.5)
        class Field(torch.nn.Module):
            centering = 'none'
            def __init__(self):
                super().__init__()
                from types import SimpleNamespace
                self.config = SimpleNamespace(length_scale=1.)
                self.value = torch.nn.Parameter(torch.tensor(.2, dtype=torch.float64))
                self.calls = 0
            def encode_history(self, history, *args):
                return history

            def predict_prefixes_cached(self, noisy, s, cache):
                self.calls += 1
                self.noisy, self.s = noisy, s
                return self.value*noisy
        model = Field()
        batch = dict(q=torch.tensor([[[[0., 0, 0], [1, 0, 0]], [[0., 0, 0], [1, 1, 0]]]], dtype=torch.float64),
                     mask=torch.ones(1, 2, dtype=torch.bool), atomic_numbers=torch.ones(1, 2, dtype=torch.long),
                     masses=torch.ones(1, 2), h=torch.ones(1))
        total, _, parts = prefix_flow_loss(model, batch, 1, config, torch.Generator().manual_seed(9))
        self.assertEqual(model.calls, 1)
        end = model.noisy+(1-model.s[..., None, None])*model.value*model.noisy
        expected_local = ((end[..., 1, :]-end[..., 0, :]).norm(dim=-1)-2**.5).square().mean()
        torch.testing.assert_close(parts['local_distance_loss'], expected_local.detach())
        local_gradient = torch.autograd.grad(expected_local, model.value, retain_graph=True)[0]
        total.backward()
        total_gradient = model.value.grad.clone()
        pure, _, _ = prefix_flow_loss(model, batch, 1, replace(config, local_distance_weight=0.), torch.Generator().manual_seed(9))
        torch.testing.assert_close(pure.detach(), parts['fm_loss'])
        model.zero_grad(); pure.backward()
        torch.testing.assert_close(total_gradient-model.value.grad, .5*local_gradient)
        with self.assertRaisesRegex(ValueError, 'periodic'):
            prefix_flow_loss(model, {**batch, 'pbc': torch.ones(1, 3, dtype=torch.bool)}, 1, config)
        for cutoff in (0., -1., float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                AtomicFlowConfig(local_distance_cutoff=cutoff)

    def test_epoch_log_fm_selection_and_checkpoint_require_no_bonds(self):
        from molrelay.experiment import Experiment
        from molrelay._training.engine import Settings, fit
        from molrelay.checkpoint import load_model
        from molrelay.atomic_flow import atomic_rollout
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = trajectories((8, 8), splits=[0, 1])
            data.values['q'] *= .001
            data.save(root/'data.pt')
            settings = Settings(epochs=1, batch_size=2, device='cpu', scheduler_patience=None, early_stopping_patience=None)
            recipe = dict(network=dict(width=8, condition_layers=1, flow_layers=1, heads=2, radial_basis=4),
                          flow=dict(local_distance_weight=.5, local_distance_cutoff=3.5), generation=dict(history_frames=3))
            experiment = Experiment(str(root/'data.pt'), settings, recipe)
            old_recipe = experiment.recipe()
            del old_recipe['flow']['local_distance_cutoff']
            with self.assertRaisesRegex(ValueError, 'recipe|structure'):
                fit(experiment, root/'old', settings, dict(recipe=old_recipe), dry_run=True)
            with redirect_stdout(io.StringIO()):
                fit(experiment, root/'run', settings)
            row = torch.load(root/'run/last.pt', weights_only=True)['metrics']
            self.assertAlmostEqual(row['train_loss'], row['train_components']['total_loss'])
            self.assertAlmostEqual(row['ema_validation'], row['ema_validation_components']['fm_loss'])
            for stage in ('train_components', 'validation_components', 'ema_validation_components'):
                parts = row[stage]
                self.assertAlmostEqual(parts['total_loss'], parts['fm_loss']+parts['weighted_local_distance_loss'], places=6)
            model, flow, gen = load_model(root/'run/best.pt')
            result = atomic_rollout(model, data.values['q'][:1, :1], data.values['atomic_numbers'][:1],
                data.values['masses'][:1], data.values['mask'][:1], torch.ones(1), 1, config=flow, steps=1, history_frames=gen["history_frames"])
            self.assertTrue(torch.isfinite(result['q']).all())

if __name__ == '__main__':
    unittest.main()
