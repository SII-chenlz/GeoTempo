"""Sampling reports committed frames without altering generated coordinates."""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml

from molrelay.atomic import AtomicCausalFlow, AtomicConfig
from molrelay.atomic_flow import AtomicFlowConfig, atomic_rollout
from molrelay.inference import main
from molrelay.experiment import Experiment
from molrelay._training.engine import Settings


class SamplingProgressTests(unittest.TestCase):
    def test_progress_preserves_samples(self):
        class Field:
            training = False

            def encode_history(self, q, *args):
                return SimpleNamespace(frames=q.shape[1])

            def predict_cached(self, q, s, cache):
                return torch.full_like(q, .2)

        history = torch.zeros(1, 1, 1, 3, dtype=torch.float64)
        args = (Field(), history, torch.tensor([[1]]), torch.ones(1, 1),
                torch.ones(1, 1, dtype=torch.bool), torch.ones(1), 5)
        expected = [1]*5
        updates = []
        results, random_states = [], []
        for callback in (None, updates.append):
            generator = torch.Generator().manual_seed(3)
            results.append(atomic_rollout(*args, steps=2, history_frames=3,
                config=AtomicFlowConfig(),
                generator=generator, on_progress=callback))
            random_states.append(generator.get_state())
        self.assertEqual(updates, expected)
        self.assertEqual(sum(updates), 5)
        torch.testing.assert_close(results[0]['q'], results[1]['q'], atol=0, rtol=0)
        self.assertEqual(results[0]['nfe'], results[1]['nfe'])
        self.assertTrue(torch.equal(*random_states))

    def test_legacy_serial_sources_and_clean_histories(self):
        class UnitField:
            training = False

            def encode_history(self, history, *args):
                histories.append(history.clone())
                return history

            def predict_cached(self, q, s, cache):
                evaluations.append((q.clone(), s.clone()))
                return torch.ones_like(q)

        initial = torch.zeros(1, 1, 1, 3, dtype=torch.float64)
        atoms = torch.ones(1, 1)
        for method in ("euler", "midpoint"):
            for capacity in (1, 3):
                histories, evaluations, progress, anchors = [], [], [], []

                def reference(q, *args, **kwargs):
                    anchors.append(q.clone())
                    return q + 2.

                with patch("molrelay.atomic_flow.source", side_effect=reference):
                    result = atomic_rollout(UnitField(), initial, atoms.long(), atoms, atoms.bool(),
                                            torch.ones(1), 5, history_frames=capacity, steps=2,
                                            method=method, on_progress=progress.append,
                                            config=AtomicFlowConfig(noise_protocol="legacy_serial"))
                raw = [0.]
                offsets = [0., .5] if method == "euler" else [0., .25, .5, .75]
                self.assertEqual(result["nfe"], 5*len(offsets))
                self.assertEqual(result["history_encodes"], 5)
                for j in range(5):
                    expected = initial.new_tensor(raw[-capacity:])
                    torch.testing.assert_close(histories[j][0, :, 0, 0], expected)
                    torch.testing.assert_close(anchors[j].flatten()[0], expected[-1])
                    for k, progress_time in enumerate(offsets):
                        coords, time = evaluations[j*len(offsets) + k]
                        self.assertEqual(coords.shape, initial[:, 0].shape)
                        torch.testing.assert_close(coords[0, 0, 0], expected[-1] + 2 + progress_time)
                        self.assertEqual(time.item(), progress_time)
                    raw.append(raw[-1] + 3.)
                torch.testing.assert_close(result["q"][0, :, 0, 0], initial.new_tensor(raw[1:]))
                self.assertEqual(progress, [1]*5)
        with self.assertRaisesRegex(ValueError, "nonempty initial history"):
            atomic_rollout(UnitField(), initial[:, :0], atoms.long(), atoms, atoms.bool(),
                           torch.ones(1), 2)

    def test_identical_recent_history_erases_different_seeds(self):
        torch.manual_seed(39)
        model = AtomicCausalFlow(AtomicConfig(width=8, condition_layers=2, flow_layers=2,
                                              heads=2, radial_basis=4)).double().eval()
        first = torch.randn(1, 1, 3, 3, dtype=torch.float64)
        numbers = torch.tensor([[6, 1, 8]])
        molecule = (numbers, first.new_tensor([[12, 1, 16]]), numbers > 0, first.new_tensor([.25]))
        flow = AtomicFlowConfig(history_translation_noise=.3, history_clean_probability=0.)
        predict = model.predict_cached

        def run(seed):
            generator = torch.Generator().manual_seed(138)
            step = 0

            def match_first_three(q, clocks, cache):
                nonlocal step
                step += 1
                if step == 1:
                    return -q  # Euler commits exactly zero from either seed.
                if step <= 3:
                    return torch.ones_like(q) * step  # Identical latest anchors and source draws.
                return predict(q, clocks, cache)

            with patch.object(model, "predict_cached", side_effect=match_first_three), patch.object(
                    model, "encode_history", wraps=model.encode_history) as encoder:
                result = atomic_rollout(model, seed, *molecule, 4, steps=1, method="euler",
                                        history_frames=3, config=flow, generator=generator)
            self.assertEqual([args.args[0].shape[1] for args in encoder.call_args_list], [1, 2, 3, 3])
            return result["q"], encoder.call_args.args[0], generator.get_state()

        altered = first.clone()
        altered[:, 0, 1] += 2.
        a, condition_a, state_a = run(first)
        b, condition_b, state_b = run(altered)
        torch.testing.assert_close(a[:, :3], b[:, :3], rtol=0, atol=0)
        torch.testing.assert_close(condition_a, condition_b, rtol=0, atol=0)
        torch.testing.assert_close(state_a, state_b)
        torch.testing.assert_close(a[:, 3], b[:, 3], rtol=0, atol=0)

    def test_cli_displays_generated_frame_total(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root/'data.pt'
            torch.save(dict(q=torch.randn(3, 8, 2, 3)*.1, times=torch.arange(8.)[None].expand(3, -1),
                atomic_numbers=torch.tensor([8, 1]), masses=torch.tensor([16., 1.]),
                mask=torch.ones(2, dtype=torch.bool), group_ids=torch.arange(3),
                splits=torch.arange(3), metadata=dict(representation='cartesian_positions',
                units=dict(length='angstrom', time='ps', mass='u'))), data)
            experiment = Experiment(str(data), Settings(device='cpu'), dict(
                network=dict(width=8, condition_layers=1, flow_layers=1, heads=2, radial_basis=4),
                generation=dict(history_frames=4)))
            checkpoint = root/'weights.pt'
            torch.save(dict(runtime_version=1, model=experiment.model.state_dict(),
                            recipe=experiment.recipe()), checkpoint)
            config = root/'inference.yaml'
            config.write_text(yaml.safe_dump(dict(checkpoint=str(checkpoint), data=str(data),
                output=str(root/'run/samples.xyz'), sampling=dict(split='test',frames=5, steps=3, method='euler'))))
            stderr, stdout = io.StringIO(), io.StringIO()
            with redirect_stderr(stderr), redirect_stdout(stdout):
                main(['--config', str(config)])
            self.assertIn('Generating', stderr.getvalue())
            self.assertIn('5/5', stderr.getvalue())
            self.assertIn('frame', stderr.getvalue())
            self.assertIn('frames=5', stdout.getvalue())
            xyz = root/'run/samples.xyz'
            self.assertTrue(xyz.exists())
            self.assertEqual(len(xyz.read_text().splitlines()),5*4)


if __name__ == '__main__':
    unittest.main()
