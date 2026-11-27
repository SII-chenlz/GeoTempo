import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from molrelay import atomic_flow
from molrelay._training.engine import Settings
from molrelay.checkpoint import load_model
from molrelay.experiment import Experiment
from test_training_windows import trajectories


class NoiseProtocolTests(unittest.TestCase):
    def test_rollout_encodes_clean_windows_and_uses_last_committed_source(self):
        from molrelay.atomic import AtomicCausalFlow, AtomicConfig
        model = AtomicCausalFlow(AtomicConfig(width=8, heads=2, condition_layers=1, flow_layers=1,
                                              radial_basis=4)).double().eval()
        initial = torch.arange(18, dtype=torch.float64).reshape(1, 3, 2, 3) / 10
        numbers = torch.tensor([[1, 6]])
        for protocol in ("completed_frame", "legacy_serial"):
            with self.subTest(protocol=protocol):
                cfg = atomic_flow.AtomicFlowConfig(noise_protocol=protocol, history_translation_noise=0.4,
                                                   history_clean_probability=0)
                with patch.object(atomic_flow, 'source', wraps=atomic_flow.source) as births, patch.object(
                        model, 'encode_history', wraps=model.encode_history) as encoder:
                    sampled = atomic_flow.atomic_rollout(model, initial, numbers, numbers.double(), numbers.bool(),
                        initial.new_ones(1), 4, steps=2, history_frames=3, config=cfg,
                        generator=torch.Generator().manual_seed(295))
                trajectory = torch.cat((initial, sampled['q']), dim=1)
                self.assertEqual(encoder.call_count, 4)
                self.assertEqual(births.call_count, 4)
                for frame in range(4):
                    window = trajectory[:, frame:frame + 3]
                    torch.testing.assert_close(encoder.call_args_list[frame].args[0], window, rtol=0, atol=0)
                    torch.testing.assert_close(births.call_args_list[frame].args[0], window[:, -1], rtol=0, atol=0)

    def test_preexisting_serial_checkpoint_preserves_protocol_at_inference_and_resume(self):
        settings = Settings(epochs=1, device='cpu')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / 'data.pt'
            trajectories((12, 12), splits=[0, 1]).save(data)
            options = dict(generation=dict(history_frames=3, window_frames=4),
                           network=dict(width=8, heads=2, condition_layers=1, flow_layers=1, radial_basis=4))
            exp = Experiment(str(data), settings, options)
            recipe = exp.recipe()
            self.assertEqual(recipe['flow'].pop('noise_protocol'), 'completed_frame')
            checkpoint = root/'last.pt'
            torch.save(dict(runtime_version=1, recipe=recipe, settings=asdict(settings),
                            completed_epochs=0, global_step=0, best=1., model=exp.model.state_dict(),
                            data_path=str(data)), checkpoint)
            _, config, _ = load_model(checkpoint)
            self.assertEqual(config.noise_protocol, 'legacy_serial')
            path = root/'train.yaml'
            path.write_text(yaml.safe_dump(dict(data=str(data), output=str(root))))
            train = Path(__file__).resolve().parents[1]/'train.py'
            result = subprocess.run([sys.executable, str(train), '--config', str(path), '--resume',
                                     str(checkpoint), '--dry-run'], check=True, text=True, capture_output=True)
            report = json.loads(result.stdout)
            self.assertFalse(report['training_started'])
            self.assertEqual(report['recipe']['flow']['noise_protocol'], 'legacy_serial')
