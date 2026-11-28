import io
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import torch

from molrelay.atomic import AtomicConfig, AtomicCausalFlow
from molrelay.atomic_data import AtomicTrajectories, RollingAtomicWindows
from molrelay.atomic_flow import AtomicFlowConfig, atomic_rollout, prefix_flow_loss
from molrelay.causal import attend
from molrelay.cli import main
from molrelay.inference import main as infer
from inference_helpers import read_xyz
from molrelay.configuration import read_config
from molrelay.checkpoint import load_model


torch.set_num_threads(1)


class AtomicTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.config = AtomicConfig(width=32, condition_layers=2, flow_layers=3, heads=4, radial_basis=8)
        self.model = AtomicCausalFlow(self.config).double().eval()
        self.q = torch.randn(2, 5, 3, 3, dtype=torch.float64)*.3
        self.z = torch.tensor([[8, 1, 1], [6, 1, 0]])
        self.mass = torch.tensor([[16., 1, 1], [12, 1, 0]], dtype=self.q.dtype)
        self.mask = self.z > 0
        self.h = self.q.new_tensor([.01, .02])
        self.flow = AtomicFlowConfig()
        self.gen = dict(representation="atomic_positions", history_frames=3, stride=1, time_unit="ps")

    def call(self, q=None, history=None, z=None, mass=None, mask=None):
        return self.model(self.q[:, 3] if q is None else q, .4,
                          self.q[:, :3] if history is None else history,
                          self.z if z is None else z, self.mass if mass is None else mass,
                          self.h, self.mask if mask is None else mask)["dq_ds"]

    def test_independent_depths_and_condition_parameters(self):
        self.assertEqual((AtomicConfig().condition_layers, AtomicConfig().flow_layers), (3, 5))
        condition = self.model.condition_encoder
        flow = self.model.flow_encoder
        self.assertEqual((len(condition.layers), len(flow.layers)), (2, 3))
        self.assertFalse({id(p) for p in condition.parameters()} & {id(p) for p in flow.parameters()})
        previous = self.call()
        frozen_flow = {name: p.detach().clone() for name, p in flow.named_parameters()}
        with torch.no_grad():
            condition.atom_embedding.weight[:, 0] += .5
        self.assertGreater(float((self.call()-previous).abs().max().detach()), 1e-8)
        for name, p in flow.named_parameters():
            torch.testing.assert_close(p, frozen_flow[name], atol=0, rtol=0)
        counts = self.model.parameter_counts()
        self.assertEqual(counts['condition']+counts['flow'], counts['total'])
        self.assertEqual(counts['spatial']+counts['temporal']+counts['input_readout'], counts['total'])
        for overrides in ({'condition_layers': 0}, {'flow_layers': 0}):
            with self.assertRaises(ValueError):
                AtomicConfig(**overrides)

    def test_small_molecule_equivariance_permutation_padding_and_history(self):
        expected = self.call()
        rotation, _ = torch.linalg.qr(torch.randn(3, 3, dtype=self.q.dtype))
        for transform in (rotation, torch.diag(self.q.new_tensor([-1., 1, 1]))):
            result = self.call(q=self.q[:, 3]@transform, history=self.q[:, :3]@transform)
            torch.testing.assert_close(result, expected@transform, atol=1e-8, rtol=1e-8)
        translated = self.call(q=self.q[:, 3]+10, history=self.q[:, :3]+10)
        torch.testing.assert_close(translated, expected, atol=1e-8, rtol=1e-8)
        order = [2, 0, 1]
        permuted = self.call(q=self.q[:, 3, order], history=self.q[:, :3, order],
                             z=self.z[:, order], mass=self.mass[:, order], mask=self.mask[:, order])
        torch.testing.assert_close(permuted, expected[:, order], atol=1e-8, rtol=1e-8)
        changed = self.q.clone()
        changed[1, :, 2] += 100
        padded = self.call(q=changed[:, 3], history=changed[:, :3])
        torch.testing.assert_close(padded, expected)
        changed = self.q[:, :3].clone()
        changed[:, 1, 0] += .5
        self.assertGreater(float((self.call(history=changed)-expected).abs().max().detach()), 1e-8)

    def test_single_frame_history_and_reversed_depths(self):
        for condition_layers, flow_layers in ((1, 3), (3, 1)):
            config = AtomicConfig(width=16, condition_layers=condition_layers,
                                  flow_layers=flow_layers, heads=4, radial_basis=4)
            model = AtomicCausalFlow(config).double().eval()
            q = self.q[:, :2]
            s = q.new_full((2, 1), .4)
            direct = model(q[:, 1], s[:, 0], q[:, :1], self.z, self.mass, self.h, self.mask)['dq_ds']
            cache = model.encode_history(q[:, :1], self.z, self.mass, self.mask, self.h)
            parallel = model.predict_prefixes_cached(q[:, 1:], s, cache)[:, 0]
            torch.testing.assert_close(direct, parallel, atol=1e-9, rtol=1e-9)
            direct.square().mean().backward()
            for part in (model.condition_encoder, model.flow_encoder, model.history_projections):
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in part.parameters()))

    def test_fixed_history_query_is_reused_as_current_state_changes(self):
        config = replace(self.config, flow_history_query="fixed")
        model = AtomicCausalFlow(config).double().eval()
        queries = []
        model.flow_encoder.layers[0].register_forward_pre_hook(
            lambda module, args, kwargs: queries.append(kwargs['history_query']), with_kwargs=True)
        q = self.q[:, :3]
        molecule = (self.z, self.mass, self.mask, self.h)
        s = q.new_full((2, 1), .4)
        cache = model.encode_history(q[:, :2], *molecule)
        predicted = model.predict_cached(q[:, -1], s[:, 0], cache)
        later = model.predict_cached(q[:, -1] + .02, .85, cache)
        self.assertIs(queries[0], queries[1])
        self.assertGreater(float((later-predicted).abs().max().detach()), 1e-8)
        torch.testing.assert_close(later[1, 2], torch.zeros_like(later[1, 2]))
        predicted.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_fixed_history_query_keeps_joint_attention_over_valid_keys(self):
        keys = torch.tensor([[[[1., 0.], [2., 0.], [0., 1.], [0., 100.]]]])
        history_query = torch.tensor([[[[1., 0.]]]])
        allowed = torch.tensor([[[True, True, True, False]]])
        for current in (1., 3.):
            query = torch.tensor([[[[0., current]]]])
            _, weights = attend(query, keys, keys, allowed, history_query=history_query, history_tokens=2)
            expected = (torch.tensor([1., 2., current])/math.sqrt(2)).softmax(-1)
            torch.testing.assert_close(weights[0, 0, 0, :3], expected)
            self.assertEqual(float(weights[0, 0, 0, 3]), 0.)

    def test_same_atom_flow_matches_dense_mask_for_training_and_sampling(self):
        model = AtomicCausalFlow(replace(self.config, flow_history_query="same_atom")).double().eval()
        # Keep the randomly initialized velocity field stable over 20 generated frames.
        with torch.no_grad():
            self.model.readout.vector_projection.weight.mul_(.05)
        model.load_state_dict(self.model.state_dict())
        clean, noisy = self.q[:, :3], self.q[:, 1:4]
        clocks = self.q.new_tensor([[.1, .3, .7], [.2, .4, .8]])
        molecule = (self.z, self.mass, self.mask, self.h)
        atoms = clean.shape[2]
        dense_run = self.model.flow_encoder._run

        def masked_run(q, s, numbers, masses, mask, h, frames, allowed, *args, **kwargs):
            frames = frames[0]
            history = allowed.shape[-1]//atoms - len(frames)
            key_frames = torch.cat((torch.arange(history, device=q.device), frames))
            same_frame = frames[:, None] == key_frames
            same_atom = torch.eye(atoms, dtype=torch.bool)
            visible = same_frame[:, None, :, None] | same_atom[None, :, None, :]
            allowed = allowed & visible.reshape(len(frames)*atoms, -1)
            return dense_run(q, s, numbers, masses, mask, h, frames.expand(len(q), -1),
                             allowed, *args, **kwargs)

        def fields(flow):
            cache = flow.encode_history(clean, *molecule)
            return (flow.predict_prefixes_cached(noisy, clocks, cache),
                    flow.predict_cached(noisy[:, -1], clocks[:, -1], cache))

        batch = dict(q=self.q[:, :4], atomic_numbers=self.z, masses=self.mass, mask=self.mask, h=self.h)

        def training_loss(flow):
            return prefix_flow_loss(flow, batch, 3, self.flow, torch.Generator().manual_seed(26))[0]

        def rollout(flow, observed):
            initial = clean[:, :1] + .01*self.q.new_tensor(range(observed))[None, :, None, None]
            return atomic_rollout(flow, initial, *molecule, 20, steps=20, history_frames=10,
                                  generator=torch.Generator().manual_seed(40))["q"]

        with patch.object(self.model.flow_encoder, "_run", side_effect=masked_run):
            expected = fields(self.model)
            expected_loss = training_loss(self.model)
            expected_rollouts = [rollout(self.model, observed) for observed in (1, 10)]
        actual = fields(model)
        actual_loss = training_loss(model)
        for observed, reference in zip(actual, expected):
            torch.testing.assert_close(observed, reference, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(actual_loss, expected_loss, atol=1e-10, rtol=1e-10)
        for observed, reference in zip(
                torch.autograd.grad(actual_loss, model.parameters()),
                torch.autograd.grad(expected_loss, self.model.parameters())):
            torch.testing.assert_close(observed, reference, atol=1e-10, rtol=1e-10)
        for observed, reference in zip((1, 10), expected_rollouts):
            torch.testing.assert_close(rollout(model, observed), reference, atol=1e-10, rtol=1e-10)

    def test_fourth_attention_term_and_gradient(self):
        spatial = self.model.flow_encoder.layers[0].spatial
        scalar = torch.randn(3, 32, dtype=self.q.dtype)
        vector = torch.randn(3, 3, 32, dtype=self.q.dtype)
        edges = torch.tensor([[0, 1], [1, 2]])
        distance = self.q.new_tensor([1., 1.5])
        directions = self.q.new_tensor([[1., 0, 0], [0, 1, 0]])
        ef = torch.randn(2, 32, dtype=self.q.dtype)
        _, _, actual = spatial.message(scalar, vector, edges, distance, directions, ef)
        transformed = spatial.node_linear(scalar).reshape(3, 4, 8)
        edge_gate = spatial.act(spatial.edge_linear(ef)).reshape(2, 4, 8)
        contraction = (vector[edges[1]]*directions[..., None]).sum(1)
        fourth = spatial.tensor_proj(contraction).reshape(2, 4, 8)
        expected = (spatial.act(transformed[edges[0]]+transformed[edges[1]]+edge_gate+fourth)*spatial.alpha).sum(-1)*spatial.cutoff(distance)[:, None]
        torch.testing.assert_close(actual, expected)
        with torch.no_grad():
            spatial.tensor_proj.weight.zero_()
        zero = spatial.message(scalar, vector, edges, distance, directions, ef)[2]
        self.assertGreater(float((actual-zero).abs().max().detach()), 1e-8)
        batch = dict(q=self.q[:, :4], atomic_numbers=self.z, masses=self.mass, mask=self.mask, h=self.h)
        loss, _, _ = prefix_flow_loss(self.model, batch, 3, self.flow)
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in self.model.parameters()))
        self.assertGreater(float(spatial.tensor_proj.weight.grad.abs().sum()), 0)
        self.assertTrue(torch.isfinite(loss))

    def test_parallel_prefix_fields_and_gradients_match_single_prefix_calls(self):
        clean = self.q[:, :3]
        noisy = torch.randn_like(clean)
        clocks = clean.new_tensor([[.1, .9, .3], [.6, .2, .8]], requires_grad=True)
        weights = torch.randn_like(noisy)
        molecule = (self.z, self.mass, self.mask, self.h)
        for mode in ("dynamic", "fixed"):
            with self.subTest(mode=mode):
                model = AtomicCausalFlow(replace(self.config, flow_history_query=mode)).double().eval()
                cache = model.encode_history(clean, *molecule)
                fields = model.predict_prefixes_cached(noisy, clocks, cache)
                expected = []
                for j in range(clean.shape[1]):
                    prefix = model.encode_history(clean[:, :j+1], *molecule)
                    expected.append(model.predict_cached(noisy[:, j], clocks[:, j], prefix))
                expected = torch.stack(expected, dim=1)
                torch.testing.assert_close(fields, expected, atol=1e-9, rtol=1e-9)
                inputs = [clocks, *model.parameters()]
                actual_grad = torch.autograd.grad((fields * weights).sum(), inputs)
                oracle_grad = torch.autograd.grad((expected * weights).sum(), inputs)
                for actual, oracle in zip(actual_grad, oracle_grad):
                    torch.testing.assert_close(actual, oracle, atol=1e-8, rtol=1e-8)

    def test_each_field_sees_only_its_clean_prefix_and_own_noisy_frame(self):
        clean = self.q[:, :3]
        noisy = torch.randn_like(clean)
        clocks = clean.new_tensor([[.1, .9, .3], [.6, .2, .8]])
        molecule = (self.z, self.mass, self.mask, self.h)
        rotation, _ = torch.linalg.qr(torch.randn(3, 3, dtype=clean.dtype))
        for mode in ("dynamic", "fixed"):
            with self.subTest(mode=mode), torch.no_grad():
                model = AtomicCausalFlow(replace(self.config, flow_history_query=mode)).double().eval()
                cache = model.encode_history(clean, *molecule)
                fields = model.predict_prefixes_cached(noisy, clocks, cache)
                changed = clean.clone()
                changed[:, 1, 0] += .7
                other = model.predict_prefixes_cached(noisy, clocks, model.encode_history(changed, *molecule))
                torch.testing.assert_close(other[:, 0], fields[:, 0])
                self.assertFalse(torch.allclose(other[:, 1], fields[:, 1]))
                changed_noisy = noisy.clone()
                changed_noisy[:, 1, 0] -= .7
                changed_clocks = clocks.clone()
                changed_clocks[:, 1] = .45
                for coords, times in ((changed_noisy, clocks), (noisy, changed_clocks)):
                    other = model.predict_prefixes_cached(coords, times, cache)
                    torch.testing.assert_close(other[:, [0, 2]], fields[:, [0, 2]])
                    self.assertFalse(torch.allclose(other[:, 1], fields[:, 1]))
                transformed = model.encode_history(clean @ rotation + 5, *molecule)
                other = model.predict_prefixes_cached(noisy @ rotation + 5, clocks, transformed)
                torch.testing.assert_close(other, fields @ rotation, atol=1e-8, rtol=1e-8)
                torch.testing.assert_close(fields[1, :, 2], torch.zeros_like(fields[1, :, 2]))

    def test_float32_coincident_single_atom_and_periodic(self):
        model = AtomicCausalFlow(self.config).float().eval()
        q = torch.zeros(1, 3, 2, 3)
        output = model(q[:, 2], .5, q[:, :2], [1, 8], [1., 16.], .01)["dq_ds"]
        output.square().sum().backward()
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        single = model(q[:, 2, :1], .4, q[:, :2, :1], [1], [1.], .01)["dq_ds"]
        self.assertEqual(single.shape, (1, 1, 3))
        self.assertTrue(torch.isfinite(single).all())
        cell = torch.eye(3)*20
        periodic = model(q[:, 2], .5, q[:, :2], [1, 8], [1., 16.], .01, cell=cell)["dq_ds"]
        torch.testing.assert_close(periodic, output)
        positions = torch.tensor([[[9.8, 0, 0], [-9.8, 0, 0]], [[14.8, 0, 0], [-14.8, 0, 0]]])
        cells = torch.stack((torch.eye(3)*20, torch.eye(3)*30))
        geometry, _, _ = model.flow_encoder.pairs(positions, cells, torch.ones(2, 3, dtype=torch.bool))
        off_diagonal = geometry.edge_index[0] != geometry.edge_index[1]
        torch.testing.assert_close(geometry.distances[off_diagonal], torch.full((4,), .4), atol=3e-6, rtol=1e-5)

    def test_accelerator_periodic_field_local_loss_and_gradient_match_cpu(self):
        devices = [d for d, available in (("cuda", torch.cuda.is_available()),
                                          ("mps", torch.backends.mps.is_available())) if available]
        if not devices:
            self.skipTest("requires CUDA or MPS")
        from molrelay.local_geometry import local_distance_loss

        def evaluate(device):
            net = self.model.float().to(device)
            coords = self.q.float().to(device)
            current = coords[:, 3].detach().requires_grad_()
            z, mask = self.z.to(device), self.mask.to(device)
            cell = torch.eye(3, device=device) * 2
            pbc = torch.tensor([True, False, True], device=device)
            velocity = net(current, .75, coords[:, :3], z, self.mass.to(current),
                           self.h.to(current), mask, cell=cell, pbc=pbc)["dq_ds"]
            local = local_distance_loss((current + .25*velocity)[:, None], coords[:, 4:5],
                                        current.new_full((len(z), 1), .75), mask, .5, 1., 2.5,
                                        cell=cell, pbc=pbc)
            grad, = torch.autograd.grad(local + velocity.square().mean(), current)
            return [v.detach().cpu() for v in (velocity, local, grad)]

        reference = evaluate("cpu")
        for device in devices:
            with self.subTest(device=device):
                for actual, expected in zip(evaluate(device), reference):
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    def test_single_site_periodic_graph_has_six_images_and_one_self_loop(self):
        cell = torch.eye(3, dtype=self.q.dtype) * 4
        points = self.q.new_zeros(1, 2, 3)
        mask = torch.tensor([[False, True]])
        geometry, _, _ = self.model.flow_encoder.pairs(points, cell, None, mask)
        self.assertEqual(geometry.edge_index.tolist(), [[1] * 7, [1] * 7])
        vectors = geometry.directions * geometry.distances[:, None]
        expected = torch.cat((cell, -cell, torch.zeros_like(cell[:1])))
        self.assertEqual(sorted(vectors.tolist()), sorted(expected.tolist()))

    @torch.no_grad()
    def test_replicated_supercell_preserves_per_atom_velocity(self):
        cell = self.q.new_tensor([[3.7, 0, 0], [.6, 4.1, 0], [.2, -.3, 4.4]])
        fractional = self.q.new_tensor([[.97, .25, .4], [.28, .6, .1], [.47, .12, .82]])
        drift = self.q.new_tensor([[.07, -.02, .03], [-.04, .03, .01], [.01, .02, -.05]])
        # Three unwrapped history frames and a distinct current state, including a boundary crossing.
        time = torch.arange(4, dtype=cell.dtype)[:, None, None]
        coords = fractional @ cell + time * drift + .003 * time.square() * drift.roll(1, dims=0)
        translations = torch.cartesian_prod(*(torch.arange(2) for _ in range(3))).to(cell) @ cell
        replicas = (coords[:, None] + translations[None, :, None]).flatten(1, 2)
        numbers = torch.tensor([6, 8, 1])
        masses = self.q.new_tensor([12., 16., 1.])
        for mode in ("dynamic", "fixed"):
            with self.subTest(mode=mode):
                model = AtomicCausalFlow(replace(self.config, flow_history_query=mode)).double().eval()
                primitive = model(coords[None, -1], .4, coords[None, :-1], numbers, masses,
                                  self.h[:1], cell=cell)["dq_ds"]
                repeated = model(replicas[None, -1], .4, replicas[None, :-1],
                                 numbers.repeat(8), masses.repeat(8), self.h[:1], cell=2*cell)["dq_ds"]
                self.assertGreater(primitive.abs().max().item(), 1e-6)
                torch.testing.assert_close(repeated.reshape(8, 3, 3), primitive.expand(8, -1, -1),
                                           atol=1e-10, rtol=1e-10)

    def test_midpoint_rebuilds_current_edges_and_keeps_history_cached(self):
        # Move the second atom across the 5 Å cutoff between the two field calls.
        q = self.q.new_tensor([[[[0, 0, 0], [6, 0, 0]]]])
        z = torch.ones(1, 2, dtype=torch.long)
        cell = (torch.eye(3, dtype=q.dtype)*16)[None]
        counts = []
        def record_edges(module, inputs, output):
            counts.append(output[0].edge_index.shape[1])

        def constant_velocity(module, inputs, output):
            velocity = torch.zeros_like(output)
            velocity[..., 1, 0] = -4.
            return velocity

        with self.model.flow_encoder.pairs.register_forward_hook(record_edges), \
             self.model.readout.register_forward_hook(constant_velocity):
            result = atomic_rollout(self.model, q, z, z.to(q), z.bool(), self.h[:1], 1, steps=1,
                                    method="midpoint", config=AtomicFlowConfig(reference_scale=1e-7,
                                    history_translation_noise=0.), cell=cell,
                                    generator=torch.Generator().manual_seed(19))
        self.assertEqual(counts, [2, 4])
        self.assertEqual((result["history_encodes"], result["nfe"]), (1, 2))

    def test_skew_slab_with_large_vacuum_uses_lattice_offsets(self):
        from itertools import product
        net = AtomicCausalFlow(replace(self.config, cutoff=8.)).float()
        cell = torch.tensor([[12., 0, 0], [4., 12, 0], [0, 0, 10000.]])
        displacement = torch.tensor([.49, .49, 0.]) @ cell
        points = torch.stack((torch.zeros_like(displacement), displacement))[None]
        flags = torch.tensor([True, True, False])
        geometry, _, _ = net.flow_encoder.pairs(points, cell, flags)
        i, j = geometry.edge_index
        vectors = (geometry.directions * geometry.distances[:, None])[(i == 0) & (j == 1)]
        images = torch.tensor([(x, y, 0) for x, y in product(range(-2, 3), repeat=2)]).float()
        want = -displacement - images @ cell
        want = want[want.norm(dim=1) < 8]
        self.assertEqual(len(vectors), len(want))
        torch.testing.assert_close(vectors[vectors[:, 0].argsort()], want[want[:, 0].argsort()])

    def test_periodic_history_and_velocity_are_independent_of_atomic_images(self):
        cell = self.q.new_tensor([[[18, 0, 0], [4, 16, 0], [1, 2, 18]]]).expand(2, -1, -1)
        flags = torch.tensor([[True, True, False], [False, False, False]])

        def evaluate(coords, box):
            cache = self.model.encode_history(coords[:, :3], self.z, self.mass, self.mask, self.h, box, flags)
            v = self.model.predict_cached(coords[:, 3], .4, cache)
            return cache.kv, v

        coords = self.q.clone().requires_grad_()
        kv, v = evaluate(coords, cell)
        torch.testing.assert_close(v[1], self.call()[1])
        grad, = torch.autograd.grad(v[0].square().sum(), coords)
        for images in ([[1, 0, 0], [0, 0, 0], [0, 0, 0]], [[2, -1, 0], [-2, 3, 0], [1, 1, 0]]):
            shift = torch.zeros_like(coords[:, :1])
            shift[0, 0] = coords.new_tensor(images) @ cell[0]
            other_kv, other_v = evaluate(coords + shift, cell)
            torch.testing.assert_close(other_v, v, atol=1e-10, rtol=1e-10)
            for k1, k2 in zip(kv, other_kv):
                for a, b in zip(k1, k2):
                    torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
        rotation = torch.linalg.qr(torch.randn_like(cell[0])).Q
        rotated = (coords @ rotation).detach().requires_grad_()
        _, rotated_v = evaluate(rotated, cell @ rotation)
        torch.testing.assert_close(rotated_v, v @ rotation, atol=1e-9, rtol=1e-9)
        rotated_grad, = torch.autograd.grad(rotated_v[0].square().sum(), rotated)
        torch.testing.assert_close(rotated_grad, grad @ rotation, atol=1e-9, rtol=1e-9)
        direction = torch.randn_like(coords)
        step = 1e-5
        with torch.no_grad():
            plus = evaluate(coords + step*direction, cell)[1][0].square().sum()
            minus = evaluate(coords - step*direction, cell)[1][0].square().sum()
        torch.testing.assert_close((plus-minus)/(2*step), (grad*direction).sum(), atol=1e-7, rtol=1e-6)

    def test_periodic_anchor_uses_cutoff_weighted_images_of_the_first_frame(self):
        cell = self.q.new_tensor([[[15, 0, 0], [4, 16, 0], [1, 2, 18]]])
        pbc = torch.tensor([[True, True, False]])
        # Atom 1 is an image of (0, -1, 0); atom 3 lies outside the cutoff.
        # Its nonperiodic fractional z coordinate must not be wrapped.
        first = self.q.new_tensor([[0, 0, 0], [4, 15, 0], [2, 0, 0], [1, 2, 18]])
        history = torch.stack((first, first * .5))[None]
        numbers = torch.ones(1, 4, dtype=torch.long)
        cache = self.model.encode_history(history, numbers, torch.ones_like(numbers).double(),
                                          numbers.bool(), self.h[:1], cell, pbc)
        cutoff = self.config.cutoff
        w1, w2 = [0.5*(1+math.cos(math.pi*r/cutoff)) for r in (1, 2)]
        expected = first.new_tensor([-2*w2, w1, 0])/(w1+w2)
        torch.testing.assert_close(cache.anchor_reference[0, 0], expected)
        torch.testing.assert_close(cache.anchor_reference[0, 3], torch.zeros_like(expected))

    def test_rollout_cache_parity(self):
        args = (self.model, self.q[:, :1], self.z, self.mass, self.mask, self.h, 5)
        cached = atomic_rollout(*args, config=self.flow, steps=2, history_frames=3, generator=torch.Generator().manual_seed(3))
        plain = atomic_rollout(*args, config=self.flow, steps=2, history_frames=3, generator=torch.Generator().manual_seed(3), use_cache=False)
        torch.testing.assert_close(cached["q"], plain["q"], atol=1e-8, rtol=1e-8)
        self.assertEqual((cached["nfe"], cached["history_encodes"]), (20, 5))
        torch.testing.assert_close(cached["history"], cached["q"][:, -1:])

    def test_dataset_units_split_and_cli_sampling(self):
        values = dict(q=self.q, times=torch.arange(5, dtype=self.q.dtype).expand(2, -1)*.01,
                      atomic_numbers=self.z, masses=self.mass, mask=self.mask,
                      group_ids=torch.tensor([10, 20]), splits=torch.tensor([0, 1]),
                      metadata=dict(representation="cartesian_positions", units=dict(length="angstrom", time="ps", mass="u")))
        dataset = AtomicTrajectories(values)
        windows = RollingAtomicWindows(dataset, 4)
        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0]["q"].shape, (4, 3, 3))
        with self.assertRaisesRegex(ValueError, "cannot cross"):
            AtomicTrajectories({**values, "group_ids": torch.tensor([10, 10])})
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            data, checkpoint, sample = [root/name for name in ("data.pt", "untrained.pt", "sample.xyz")]
            raw = root/"raw.pt"
            torch.save({**values, "q": values["q"]/10, "times": values["times"]*1000,
                        "metadata": dict(representation="cartesian_positions", units=dict(length="nm", time="fs", mass="u"))}, raw)
            main(["prepare-atomic", "--input", str(raw), "--output", str(data), "--time-unit", "ps"])
            torch.testing.assert_close(AtomicTrajectories.load(data).values["q"], self.q)
            torch.save(dict(runtime_version=1, model=self.model.state_dict(), recipe=dict(network=asdict(self.config), flow=asdict(self.flow), generation=self.gen)), checkpoint)
            loaded, _, _ = load_model(checkpoint)
            self.assertIsInstance(loaded, AtomicCausalFlow)
            for key, value in loaded.state_dict().items():
                torch.testing.assert_close(value, self.model.state_dict()[key])
            main(["inspect-data", "--data", str(data)])
            sample_config = root/"inference.yaml"
            sample_config.write_text("checkpoint: untrained.pt\ndata: data.pt\noutput: sample.xyz\nsampling:\n  frames: 2\n  steps: 3\n")
            infer(["--config", str(sample_config)])
            result = read_xyz(sample)
            self.assertEqual(len(result),2)
            self.assertEqual(result[0][1].shape,(3,3))
            self.assertAlmostEqual(float(result[0][0]["Time"]),.01)
            self.assertAlmostEqual(float(result[1][0]["Time"]),.02)
        config = read_config(Path(__file__).resolve().parents[1]/"train.yaml")


if __name__ == "__main__":
    unittest.main()
