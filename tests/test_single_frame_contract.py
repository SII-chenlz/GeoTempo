"""Training contracts for single-frame fields over causal history prefixes."""
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from copy import deepcopy
import io
from pathlib import Path
import tempfile
import torch
import yaml
from molrelay.atomic import AtomicConfig, AtomicCausalFlow
from molrelay.atomic_flow import AtomicFlowConfig, perturb, prefix_flow_loss, source, validate_generation
from molrelay.local_geometry import local_distance_loss
from test_training_windows import trajectories
from molrelay.experiment import Experiment
from molrelay.checkpoint import load_model
from molrelay._training.engine import Settings, fit
from molrelay._training.configuration import read_config, read_sample_config


class SingleFrameContractTests(unittest.TestCase):
    def test_default_training_batch_size_is_global_512(self):
        self.assertEqual(Settings().batch_size, 512)
        template = read_config(Path(__file__).resolve().parents[1]/'train.yaml')
        self.assertEqual(template['training']['batch_size'], 512)

    def test_generation_history_capacity(self):
        recipe = dict(representation="atomic_positions", history_frames=1, stride=1, time_unit="fs")
        validate_generation(recipe)
        for invalid in (0, -1, True, 2.5):
            with self.assertRaisesRegex(ValueError, "history_frames"):
                validate_generation(dict(recipe, history_frames=invalid))

    def test_prefix_objective_matches_independent_single_target_gradients(self):
        torch.manual_seed(24)
        q = torch.randn(2, 4, 3, 3, dtype=torch.float64) * .3
        mask = torch.tensor([[True, True, True], [True, True, False]])
        numbers = torch.tensor([[6, 1, 8], [8, 1, 0]])
        masses = q.new_tensor([[12, 1, 16], [16, 1, 0]])
        lag = q.new_tensor([.25, .5])
        batch = dict(q=q, mask=mask, atomic_numbers=numbers, masses=masses, h=lag)
        cfg = AtomicFlowConfig(reference_scale=.2, history_translation_noise=.4,
                               history_clean_probability=0., local_distance_weight=.7,
                               local_distance_min_time=.5, local_distance_cutoff=4.)
        rng = torch.Generator().manual_seed(9)
        history = perturb(q[:, :-1], cfg, rng, mask=mask)
        refs = source(q[:, :-1], cfg, rng, mask=mask)
        clocks = torch.rand(2, 3, dtype=q.dtype, generator=rng)
        self.assertTrue((clocks < .5).any() and (clocks > .5).any())
        noisy = torch.lerp(refs, q[:, 1:], clocks[..., None, None])
        for query in ("fixed", "dynamic"):
            with self.subTest(query=query):
                model = AtomicCausalFlow(AtomicConfig(width=8, heads=2, condition_layers=1,
                    flow_layers=2, radial_basis=4, length_scale=2., flow_history_query=query)).double()
                independent = deepcopy(model)
                predictions = []
                predict = model.predict_prefixes_cached

                def record_fields(coords, times, cache):
                    torch.testing.assert_close(coords, noisy)
                    torch.testing.assert_close(times, clocks)
                    fields = predict(coords, times, cache)
                    predictions.append(fields.detach())
                    return fields

                with patch.object(model, "encode_history", wraps=model.encode_history) as encoder, patch.object(
                        model, "predict_prefixes_cached", side_effect=record_fields):
                    loss, weight, parts = prefix_flow_loss(
                        model, batch, 3, cfg, torch.Generator().manual_seed(9))
                self.assertEqual(encoder.call_count, 1)
                torch.testing.assert_close(encoder.call_args.args[0], history)
                self.assertEqual(weight, 3 * 3 * int(mask.sum()))
                joint_fields, = predictions
                fm_terms, local_terms = [], []
                for j in range(3):
                    target = q[:, j+1]
                    field = independent(noisy[:, j], clocks[:, j], history[:, :j+1],
                                        numbers, masses, lag, mask)["dq_ds"]
                    error = (field - (target - refs[:, j])) / 2.
                    fm_terms.append(error[mask].square().mean())
                    endpoint = noisy[:, j] + (1-clocks[:, j, None, None])*field
                    local = field.new_zeros(())
                    for row in range(len(q)):
                        if clocks[row, j] > cfg.local_distance_min_time:
                            pred_dist = torch.pdist(endpoint[row, mask[row]])
                            true_dist = torch.pdist(target[row, mask[row]])
                            local = local + ((pred_dist-true_dist)/2.).square().mean()*mask[row].sum()
                    local_terms.append(local / mask.sum())
                    joint_field = joint_fields[:, j]
                    joint_error = (joint_field - (target - refs[:, j])) / model.config.length_scale
                    joint_endpoint = noisy[:, j] + (1-clocks[:, j, None, None])*joint_field
                    joint_local = local_distance_loss(joint_endpoint[:, None], target[:, None],
                        clocks[:, j:j+1], mask, cfg.local_distance_min_time, model.config.length_scale,
                        cfg.local_distance_cutoff)
                    torch.testing.assert_close(joint_error[mask].square().mean(), fm_terms[-1].detach())
                    torch.testing.assert_close(joint_local, local_terms[-1].detach())
                fm = torch.stack(fm_terms).mean()
                local = torch.stack(local_terms).mean()
                total = fm + cfg.local_distance_weight * local
                for key, expected in (("position_mse", fm), ("fm_loss", fm),
                                      ("local_distance_loss", local), ("total_loss", total),
                                      ("weighted_local_distance_loss", cfg.local_distance_weight*local)):
                    torch.testing.assert_close(parts[key], expected.detach(), atol=1e-11, rtol=1e-10)
                torch.testing.assert_close(loss, total, atol=1e-11, rtol=1e-10)
                loss.backward()
                total.backward()
                for (name, param), (_, reference) in zip(model.named_parameters(), independent.named_parameters()):
                    torch.testing.assert_close(param.grad, reference.grad, atol=1e-10, rtol=1e-8, msg=name)

    def test_prefix_training_saves_loadable_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            data = trajectories((12, 12), splits=[0, 1])
            data.values['q'] *= .0001
            data.save(root/'data.pt')
            settings = Settings(device='cpu', epochs=1, batch_size=4, seed=2026)
            recipe = dict(network=dict(width=8, condition_layers=1, flow_layers=1, heads=2, radial_basis=4),
                generation=dict(history_frames=3, max_train_windows=4, max_validation_windows=4))
            experiment = Experiment(str(root/'data.pt'), settings, recipe)
            fit(experiment, root/'run', settings)
            saved = torch.load(root/'run/last.pt', weights_only=True)
            self.assertEqual(saved['completed_epochs'], 1)
            self.assertEqual(saved['global_step'], 1)
            self.assertEqual(saved['clock_features'], ['flow_progress', 'sin_pi_progress', 'log_scaled_physical_lag'])
            checkpoint = root/'run/best.pt'
            loaded, _, generation = load_model(checkpoint, weights='raw')
            self.assertEqual(generation['history_frames'], 3)
            for name, value in experiment.model.state_dict().items():
                torch.testing.assert_close(loaded.state_dict()[name], value, atol=0, rtol=0)

    def test_flow_history_query_is_restored_from_training_recipe(self):
        for mode in ('dynamic', 'fixed', 'same_atom'):
            with self.subTest(mode=mode):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    trajectories((12, 12), splits=[0, 1]).save(root/'data.pt')
                    path = root/'train.yaml'
                    path.write_text(yaml.safe_dump(dict(data='data.pt', network=dict(width=8,
                        condition_layers=1, flow_layers=1, heads=2, radial_basis=4,
                        flow_history_query=mode), generation=dict(history_frames=10))))
                    config = read_config(path)
                    recipe = {key: config[key] for key in ('network', 'generation')}
                    experiment = Experiment(config['data'], Settings(), recipe)
                    checkpoint = root/'best.pt'
                    torch.save(dict(runtime_version=1, model=experiment.model.state_dict(),
                                    recipe=experiment.recipe()), checkpoint)
                    loaded, _, generation = load_model(checkpoint)
                    self.assertEqual(loaded.config.flow_history_query, mode)
                    self.assertEqual(generation['history_frames'], 10)

    def test_sampling_configuration_has_no_multiframe_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'inference.yaml'
            config = dict(checkpoint='best.pt', data='history.pt', output='generated.xyz')
            path.write_text(yaml.safe_dump(config))
            parsed = read_sample_config(path)
            self.assertNotIn('sampling_schedule', parsed)
            self.assertNotIn('sampling_offset', parsed)
            for field, value in (('sampling_schedule', 'asynchronous'), ('sampling_offset', .5), ('ar_step', 2)):
                config['sampling'] = {field: value}
                path.write_text(yaml.safe_dump(config))
                with self.assertRaisesRegex(ValueError, 'unknown sampling settings'):
                    read_sample_config(path)
