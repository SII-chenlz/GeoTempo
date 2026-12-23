"""Compatibility checks for the opt-in small-molecule inference graph."""
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from molrelay._training.configuration import read_sample_config
from molrelay.atomic import AtomicCausalFlow, AtomicConfig
from molrelay.atomic_flow import AtomicFlowConfig, atomic_rollout
from molrelay.features import relative_pairs


class FlowGraphTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.config = AtomicConfig(width=16, heads=2, radial_basis=4, flow_layers=2,
                                   condition_layers=1, cutoff=1.25, length_scale=2.,
                                   flow_history_query="same_atom")
        self.model = AtomicCausalFlow(self.config, centering="geometric_per_frame").eval()
        self.flow = AtomicFlowConfig(centering=self.model.centering, reference_scale=.1)
        z = torch.tensor([[6, 1, 1], [6, 1, 0]])
        self.args = (torch.randn(2, 3, 3, 3), z, torch.ones_like(z).float(), z > 0, torch.ones(2))

    def test_config_opt_in(self):
        config = dict(checkpoint='best.pt', data='history.pt', output='generated.xyz')
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'inference.yaml'

            def parse(**settings):
                path.write_text(yaml.safe_dump(dict(config, sampling=settings)))
                return read_sample_config(path)['cuda_graph']

            self.assertFalse(parse())
            self.assertTrue(parse(cuda_graph=True))
            with self.assertRaisesRegex(ValueError, 'cuda_graph'):
                parse(cuda_graph=1)
            with self.assertRaisesRegex(ValueError, 'cache'):
                parse(cuda_graph=True, cache=False)

    def test_unsupported_opt_in_fails_before_sampling(self):
        rng = torch.Generator().manual_seed(10)
        original = rng.get_state()
        for error, options in [('CUDA float32', {}), ('cache', dict(use_cache=False)),
                               ('nonperiodic', dict(cell=torch.eye(3)))]:
            with self.assertRaisesRegex(ValueError, error):
                atomic_rollout(self.model, *self.args, 1, config=self.flow, generator=rng,
                               cuda_graph=True, **options)
        for setting in [dict(local_attention=True), dict(flow_history_query='dynamic')]:
            model = AtomicCausalFlow(AtomicConfig(**setting)).eval()
            with self.assertRaisesRegex(ValueError, 'same_atom'):
                atomic_rollout(model, *self.args, 1, generator=rng, cuda_graph=True)
        self.assertTrue(torch.equal(original, rng.get_state()))

    @torch.no_grad()
    def test_candidate_pairs_follow_cutoff_and_padding(self):
        model = self.model.double()
        history, z, masses, mask, h = self.args
        cache = model.encode_history(history.double(), z, masses.double(), mask, h.double())
        q = torch.zeros_like(cache.anchor)
        q[:, 2, 1] = 1.
        q[1, 2] = 100.
        edges = relative_pairs(q, mask).edge_index
        self.assertEqual(edges.shape[1], 3**2 + 2**2)
        for distance in (1., 2.5, 5., .5):
            q[:, 1, 0] = distance
            expected = model.predict_cached(q, .3, cache)
            actual = model.predict_cached(q, .3, cache, candidate_edges=edges)
            torch.testing.assert_close(actual, expected, rtol=1e-11, atol=1e-11)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph requires a GPU")
    @torch.no_grad()
    def test_replay_updates_history_and_preserves_inputs(self):
        model = self.model.cuda()
        original = {k: v.clone() for k, v in model.state_dict().items()}
        for start, method in ((1, 'midpoint'), (3, 'euler')):
            args = [x.cuda() for x in self.args]
            args[0] = args[0][:, :start]
            saved = args[0].clone()

            def run(**options):
                rng = torch.Generator(device='cuda').manual_seed(21)
                return atomic_rollout(model, *args, 8, config=self.flow, history_frames=3,
                                      steps=3, method=method, generator=rng, **options)

            expected = run()
            actual = run(cuda_graph=True)
            self.assertEqual(expected['nfe'], actual['nfe'])
            self.assertEqual(expected['history_encodes'], actual['history_encodes'])
            torch.testing.assert_close(actual['q'], expected['q'], atol=2e-5, rtol=2e-5)
            self.assertTrue(torch.equal(saved, args[0]))
        self.assertEqual(set(original), set(model.state_dict()))
        for k, value in model.state_dict().items():
            self.assertTrue(torch.equal(original[k], value))
