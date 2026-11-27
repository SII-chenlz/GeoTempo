"""Actual-lag windows, balanced identities and deterministic worker streams."""
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from molrelay.atomic_data import AtomicTrajectories, RollingAtomicWindows


def trajectories(lengths=(1000,), splits=None, systems=None, intervals=None):
    count, frames = len(lengths), max(lengths)
    q = torch.zeros(count, frames, 2, 3)
    times = torch.zeros(count, frames, dtype=torch.float64)
    for i, length in enumerate(lengths):
        q[i, :, 0, 0] = i*10000 + torch.arange(frames).clamp_max(length-1)
        q[i, :, 1, 0] = -q[i, :, 0, 0]
        times[i] = torch.arange(frames)*((intervals or [1.]*count)[i])
    values = dict(q=q, times=times, frame_lengths=torch.tensor(lengths),
        atomic_numbers=torch.tensor([1, 8]), masses=torch.tensor([1., 16.]),
        mask=torch.ones(2, dtype=torch.bool), group_ids=torch.arange(count),
        splits=torch.tensor(splits or [0]*count),
        metadata=dict(representation='cartesian_positions', units=dict(length='angstrom', time='ps', mass='u')))
    if systems is not None:
        values['system_ids'] = torch.tensor(systems)
    return AtomicTrajectories(values)


def identify(sample):
    first = int(sample['q'][0, 0, 0])
    return first//10000, first % 10000


def loader_values(dataset, generator, workers):
    return [(batch['q'].clone(), batch['h'].clone()) for batch in
            DataLoader(dataset, batch_size=8, num_workers=workers, generator=generator)]


class TrainingWindowTests(unittest.TestCase):
    def test_short_lags_reach_tail_starts_with_deterministic_epoch_size(self):
        dataset = RollingAtomicWindows(trajectories(), 8, lag_range=[1, 100])
        self.assertEqual(len(dataset), 300)
        torch.manual_seed(912)
        starts = []
        for _ in range(3000):
            sample = dataset[0]
            d = int(sample['h'])
            _, start = identify(sample)
            self.assertEqual(sample['q'].shape, (8, 2, 3))
            self.assertLess(start+(len(sample['q'])-1)*d, 1000)
            if d == 1:
                starts.append(start)
        self.assertGreater(max(starts), 900)
        with self.assertRaises(IndexError):
            dataset[len(dataset)]

    def test_actual_lag_distribution_and_eligible_system_balance(self):
        data = trajectories((5, 5, 7, 60), systems=[7, 7, 7, 9])
        dataset = RollingAtomicWindows(data, 3, lag_range=[1, 4], samples_per_epoch=12000)
        self.assertEqual(len(dataset), 12000)
        torch.manual_seed(701)
        counts = torch.zeros(4, 4, dtype=torch.long)
        reached_tail = False
        for index in range(len(dataset)):
            sample = dataset[index]
            d = int(sample['h'])
            trajectory, start = identify(sample)
            counts[d-1, trajectory] += 1
            self.assertLess(start+(len(sample['q'])-1)*d, [5, 5, 7, 60][trajectory])
            reached_tail |= d == 1 and trajectory == 3 and start >= 50
        probabilities = counts.sum(1).double()/counts.sum()
        expected = torch.tensor([math.log((d+1)/d)/math.log(5) for d in range(1, 5)])
        torch.testing.assert_close(probabilities, expected.double(), atol=.015, rtol=0)
        for d in (1, 2, 3):
            self.assertAlmostEqual(float(counts[d-1, :3].sum()/counts[d-1].sum()), .5, delta=.035)
        within = counts[:2, :3].sum(0).double()
        torch.testing.assert_close(within/within.sum(), torch.full((3,), 1/3, dtype=torch.float64), atol=.035, rtol=0)
        self.assertEqual(int(counts[2, :2].sum()), 0)
        self.assertEqual(int(counts[3, :3].sum()), 0)
        self.assertTrue(reached_tail)

    def test_padding_split_boundaries_and_physical_interval(self):
        data = trajectories((25, 8, 40, 30), splits=[0, 0, 1, 2], systems=[0, 1, 2, 3],
                            intervals=[.5, 2., 1., 1.])
        dataset = RollingAtomicWindows(data, 4, lag_range=[1, 5])
        self.assertEqual(len(dataset), 10)
        torch.manual_seed(53)
        seen = set()
        for _ in range(800):
            sample = dataset[0]
            i, start = identify(sample)
            seen.add(i)
            self.assertIn(i, (0, 1))
            d = int((sample['q'][1, 0, 0]-sample['q'][0, 0, 0]))
            self.assertEqual(float(sample['h']), d*[.5, 2.][i])
            self.assertLess(start+(len(sample['q'])-1)*d, [25, 8][i])
            self.assertEqual(sample['q'].shape[0], 4)
        self.assertEqual(seen, {0, 1})

    def test_only_full_windows_and_no_storage_padding(self):
        data = trajectories((2, 8, 5), splits=[0, 0, 1])
        data.values['q'][0, 2:] = -999
        training = RollingAtomicWindows(data, 4)
        batch = next(iter(DataLoader(training, batch_size=5)))
        self.assertEqual(tuple(batch['q'].shape), (5, 4, 2, 3))
        for start, q in enumerate(batch['q']):
            torch.testing.assert_close(q, data.values['q'][1, start:start+4])
        validation = RollingAtomicWindows(data, 4, split=1, lag_range=[1, 4])
        self.assertEqual(len(validation), 2)
        for start, item in enumerate(validation):
            self.assertEqual(float(item['h']), 1.)
            torch.testing.assert_close(item['q'], data.values['q'][2, start:start+4])

    def test_unsupported_upper_lag_cannot_borrow_another_split(self):
        with self.assertRaisesRegex(ValueError, 'training lag.*support'):
            RollingAtomicWindows(trajectories((4, 100), splits=[0, 1]), 3, lag_range=[1, 4])

    def test_validation_draws_a_deterministic_lag_per_index(self):
        data = trajectories((60, 60), splits=[0, 1])
        dataset = RollingAtomicWindows(data, 3, stride=2, split=1, lag_range=[1, 4], seed=7)
        self.assertEqual(len(dataset), 52)
        for index in (0, 11, 47):
            generator = torch.Generator().manual_seed(7+100003+index)
            value = float(torch.rand((), dtype=torch.float64, generator=generator))
            d = min(4, max(1, math.floor(math.exp(value*math.log(5)))))
            expected = data.values['q'][1, index:index+3*d:d]
            torch.testing.assert_close(dataset[index]['q'][:len(expected)], expected, atol=0, rtol=0)
            self.assertEqual(float(dataset[index]['h']), d)

    def test_validation_subset_preserves_original_md17_indices_and_lags(self):
        from molrelay._training import engine
        data = trajectories((30,)*8000, splits=[1]*8000)
        for lag_range, count in (([1, 1], 16800), ([1, 2], 9600)):
            with self.subTest(lag_range=lag_range):
                pool = RollingAtomicWindows(data, 10, split=1, lag_range=lag_range, seed=2026)
                adapter = SimpleNamespace(model=torch.nn.Linear(1, 1), data_path='synthetic',
                                          datasets=(range(1), pool), recipe=lambda: {})
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    engine.fit(adapter, '.', engine.Settings(validation_fraction=.1), dry_run=True)
                self.assertEqual(json.loads(stdout.getvalue())['validation_windows'], count)
                selected = engine._validation_subset(pool, count, seed=2031)
                self.assertEqual(len(set(selected.indices)), count)
                self.assertEqual(selected.indices, engine._validation_subset(pool, count, seed=2031).indices)
                self.assertNotEqual(selected.indices, engine._validation_subset(pool, count, seed=2036).indices)
                self.assertIs(engine._validation_subset(pool, len(pool), seed=2031), pool)
                for index in (0, count-1):
                    original = pool[selected.indices[index]]
                    torch.testing.assert_close(selected[index]['q'], original['q'])
                    torch.testing.assert_close(selected[index]['h'], original['h'])

    def test_fixed_stride_includes_tail_starts_and_honors_epoch_cap(self):
        data = trajectories((20,))
        fixed = RollingAtomicWindows(data, 3, stride=2)
        self.assertEqual(len(fixed), 16)
        torch.testing.assert_close(fixed[-1]['q'], data.values['q'][0, 15:20:2])
        random = RollingAtomicWindows(data, 3, lag_range=[1, 4], max_windows=5)
        self.assertEqual(len(random), 5)

    def test_exact_epoch_budget_is_independent_of_window_and_lag_upper_bound(self):
        data = trajectories((30, 30))
        for history, upper in ((5, 5), (10, 2)):
            with self.subTest(history=history, upper=upper):
                dataset = RollingAtomicWindows(data, history, lag_range=[1, upper], samples_per_epoch=65)
                self.assertEqual(len(dataset), 65)
                self.assertEqual(dataset.training_sampling['epoch_draws'], 65)
                batches = list(DataLoader(dataset, batch_size=16))
                self.assertEqual([len(batch['q']) for batch in batches], [16, 16, 16, 16, 1])
                for batch in batches:
                    self.assertEqual(batch['q'].shape[1], history)
                    for q, lag in zip(batch['q'], batch['h']):
                        start = int(q[0, 0, 0]) % 10000
                        self.assertLess(start+(history-1)*int(lag), 30)
                with self.assertRaises(IndexError):
                    dataset[65]

    def test_explicit_budget_can_reduce_and_repeat_fixed_stride_windows(self):
        data = trajectories((10,))
        for budget, sizes in ((1, [1]), (17, [8, 8, 1])):
            with self.subTest(budget=budget):
                dataset = RollingAtomicWindows(data, 3, stride=2, samples_per_epoch=budget)
                self.assertEqual(len(dataset), budget)
                batches = list(DataLoader(dataset, batch_size=8))
                self.assertEqual([len(batch['q']) for batch in batches], sizes)
                for batch in batches:
                    self.assertTrue((batch['h'] == 2).all())
                    self.assertTrue((batch['q'][:, -1, 0, 0] < 10).all())
                with self.assertRaises(IndexError):
                    dataset[budget]

    def test_null_epoch_budget_preserves_existing_length_and_random_stream(self):
        data = trajectories((30,))
        for lag_range in (None, [1, 2]):
            with self.subTest(lag_range=lag_range):
                original = RollingAtomicWindows(data, 5, lag_range=lag_range, max_windows=7)
                explicit_null = RollingAtomicWindows(data, 5, lag_range=lag_range, max_windows=7,
                                              samples_per_epoch=None)
                self.assertEqual(len(original), len(explicit_null))
                torch.manual_seed(41)
                expected = [original[i] for i in range(len(original))]
                torch.manual_seed(41)
                actual = [explicit_null[i] for i in range(len(explicit_null))]
                for left, right in zip(expected, actual):
                    torch.testing.assert_close(left['q'], right['q'], atol=0, rtol=0)
                    self.assertEqual(float(left['h']), float(right['h']))

    def test_epoch_budget_rejects_invalid_values_conflicts_and_validation_override(self):
        data = trajectories((30, 30), splits=[0, 1])
        for value in (0, -1, True, 5.0, '5'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'samples_per_epoch'):
                RollingAtomicWindows(data, 5, lag_range=[1, 2], samples_per_epoch=value)
        with self.assertRaisesRegex(ValueError, 'max_windows'):
            RollingAtomicWindows(data, 5, lag_range=[1, 2], max_windows=10, samples_per_epoch=20)
        with self.assertRaisesRegex(ValueError, 'train'):
            RollingAtomicWindows(data, 5, split=1, lag_range=[1, 2], samples_per_epoch=20)
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            RollingAtomicWindows(data, 10, lag_range=[1, 30], samples_per_epoch=20)

    def test_experiment_epoch_budget_leaves_validation_and_null_recipe_unchanged(self):
        from molrelay.experiment import Experiment
        from molrelay._training.engine import Settings
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'data.pt'
            trajectories((30, 30), splits=[0, 1]).save(path)
            recipe = dict(network=dict(width=8, condition_layers=1, flow_layers=1, heads=2, radial_basis=4),
                          generation=dict(history_frames=4, training_lag_range=[1, 5]))
            original = Experiment(str(path), Settings(), recipe)
            explicit_null = Experiment(str(path), Settings(),
                {**recipe, 'generation': {**recipe['generation'], 'train_samples_per_epoch': None}})
            self.assertEqual(original.recipe(), explicit_null.recipe())
            requested = Experiment(str(path), Settings(),
                {**recipe, 'generation': {**recipe['generation'], 'train_samples_per_epoch': 17}})
            self.assertEqual(len(requested.datasets[0]), 17)
            self.assertEqual(requested.recipe()['generation']['train_samples_per_epoch'], 17)
            self.assertEqual(len(requested.datasets[1]), len(original.datasets[1]))
            for index in range(len(original.datasets[1])):
                torch.testing.assert_close(requested.datasets[1][index]['q'], original.datasets[1][index]['q'],
                                           atol=0, rtol=0)
                self.assertEqual(float(requested.datasets[1][index]['h']), float(original.datasets[1][index]['h']))

    def test_worker_seed_streams_and_epoch_boundary_replay(self):
        dataset = RollingAtomicWindows(trajectories((100,)), 3, lag_range=[1, 4], samples_per_epoch=128)
        for workers in (0, 2):
            with self.subTest(workers=workers):
                torch.manual_seed(62)
                generator = torch.Generator().manual_seed(73)
                first = loader_values(dataset, generator, workers)
                if workers == 2:
                    self.assertFalse(torch.equal(first[0][0], first[1][0]))
                cpu_state, loader_state = torch.get_rng_state(), generator.get_state()
                expected = loader_values(dataset, generator, workers)
                restored = RollingAtomicWindows(trajectories((100,)), 3, lag_range=[1, 4], samples_per_epoch=128)
                torch.set_rng_state(cpu_state)
                replay_generator = torch.Generator().set_state(loader_state)
                actual = loader_values(restored, replay_generator, workers)
                for left, right in zip(expected, actual):
                    for a, b in zip(left, right):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
                self.assertTrue(any(not torch.equal(a[0], b[0]) for a, b in zip(first, expected)))

    def test_system_identity_validation_and_time_gaps_are_not_silently_accepted(self):
        data = trajectories((20, 20))
        with self.assertRaises(ValueError):
            AtomicTrajectories({**data.values, 'system_ids': torch.tensor([0.5, 1.])})
        times = data.values['times'].clone()
        times[0, 10:] += 10
        with self.assertRaisesRegex(ValueError, 'uniform'):
            AtomicTrajectories({**data.values, 'times': times})

    def test_npz_system_labels_are_explicit_and_cannot_be_partially_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, system in (('train', 7), ('validation', 7), ('test', 9)):
                np.savez(root/f'{name}.npz', q=np.zeros((20, 2, 3), dtype=np.float32),
                         times=np.arange(20, dtype=float), atomic_numbers=[1, 8], masses=[1., 16.], system_id=system)
            source = dict(format='npz_trajectories', path=str(root),
                files={name: [f'{name}.npz'] for name in ('train', 'validation', 'test')},
                metadata=dict(representation='cartesian_positions', units=dict(length='angstrom', time='ps', mass='u')))
            data = AtomicTrajectories.load(source)
            self.assertEqual(data.values['system_ids'].tolist(), [7, 7, 9])
            self.assertEqual(RollingAtomicWindows(data, 3, lag_range=[1, 4]).training_sampling['system_id_source'], 'provided')
            with np.load(root/'validation.npz') as values:
                content = {key: values[key].copy() for key in values.files if key != 'system_id'}
            np.savez(root/'validation.npz', **content)
            with self.assertRaisesRegex(ValueError, 'all NPZ trajectories'):
                AtomicTrajectories.load(source)
        fallback = RollingAtomicWindows(trajectories((20, 30)), 3, lag_range=[1, 4])
        self.assertEqual(fallback.training_sampling['system_id_source'], 'per_trajectory_fallback')

    def test_dataset_counts_and_epoch_resume_replays_training(self):
        from molrelay.experiment import Experiment
        from molrelay._training.engine import Settings, fit
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = trajectories((20, 14), splits=[0, 1])
            data.values['q'] *= .0001
            path = root/'data.pt'
            data.save(path)
            recipe = dict(network=dict(width=8, condition_layers=1, flow_layers=1, heads=2, radial_basis=4),
                          generation=dict(history_frames=2, training_lag_range=[1, 4], train_samples_per_epoch=11))
            def settings(epochs):
                return Settings(epochs=epochs, batch_size=2, device='cpu', seed=17,
                                scheduler_patience=None, early_stopping_patience=None)
            torch.manual_seed(19)
            uninterrupted = Experiment(str(path), settings(2), recipe)
            self.assertEqual(uninterrupted.dataset_counts(), dict(train=1, val=1, test=0))
            self.assertEqual([len(part) for part in uninterrupted.datasets], [11, 6])
            self.assertEqual(uninterrupted.datasets[0].training_sampling['epoch_draws'], 11)
            with redirect_stdout(io.StringIO()):
                fit(uninterrupted, root/'full', settings(2))
                torch.manual_seed(19)
                first = Experiment(str(path), settings(1), recipe)
                fit(first, root/'resumed', settings(1))
                state = torch.load(root/'resumed/last.pt', weights_only=True)
                resumed = Experiment(str(path), settings(2), recipe)
                fit(resumed, root/'resumed', settings(2), checkpoint=state)
            full = torch.load(root/'full/last.pt', weights_only=True)
            actual = torch.load(root/'resumed/last.pt', weights_only=True)
            self.assertEqual(full['global_step'], 12)
            self.assertEqual(actual['global_step'], 12)
            self.assertNotIn('data_signature', actual)
            self.assertEqual(actual['frame_intervals'], [1.])
            self.assertEqual({path.name for path in (root/'full').iterdir()}, {'loss.log', 'last.pt', 'best.pt', 'experiment.json'})
            lines = (root/'full/loss.log').read_text().splitlines()
            self.assertIn('dataset train=1 val=1 test=0', '\n'.join(lines))
            epochs = [line for line in lines if '[EPOCH]' in line]
            self.assertEqual(len(epochs), 2)
            self.assertIn('save=', epochs[-1])
            self.assertFalse(any(label in '\n'.join(lines) for label in ('[BEST]', '[LAST]', '[LR]')))
            for key in ('model', 'ema_model'):
                for name, value in full[key].items():
                    torch.testing.assert_close(value, actual[key][name], atol=0, rtol=0)
            self.assertEqual(full['metrics'], actual['metrics'])


if __name__ == '__main__':
    unittest.main()
