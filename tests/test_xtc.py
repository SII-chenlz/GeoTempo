import tempfile
import unittest
import io
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

import mdtraj as md
import numpy as np
import torch

from molrelay.atomic_data import AtomicTrajectories, RollingAtomicWindows
from molrelay.experiment import Experiment, default_recipe
from molrelay._training.engine import Settings, fit


class XtcTests(unittest.TestCase):
    def test_observation_reader_selects_only_requested_history_and_no_splits(self):
        from molrelay.atomic_data import load_observed_xtc
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root)
            source = self.source(root, frame_interval=1.)
            for i in (0, 1):
                (root/f'alanine-dipeptide-{i}-250ns-nowater.xtc').unlink()
            source['files'] = ['alanine-dipeptide-2-250ns-nowater.xtc']
            with patch.object(md, 'load_xtc', side_effect=AssertionError('full trajectory load forbidden')):
                observed = load_observed_xtc(source, 0, 1, 3, 2)
            self.assertEqual(tuple(observed['q'].shape), (1, 3, 2, 3))
            self.assertEqual(float(observed['h'][0]), 2.)
            self.assertEqual(float(observed['base_time']), 5.)
            source['frame_interval'] = None
            timestamps = load_observed_xtc(source, 0, 1, 3, 2)
            torch.testing.assert_close(observed['q'], timestamps['q'])
            self.assertEqual(float(timestamps['h'][0]), 2.)
            seed = load_observed_xtc(source, 0, 6, 1, 2)
            self.assertEqual(tuple(seed['q'].shape), (1, 1, 2, 3))
            self.assertEqual(float(seed['h'][0]), 2.)
            self.assertEqual(float(seed['base_time']), 6.)
            with self.assertRaisesRegex(ValueError, 'outside'):
                load_observed_xtc(source, 0, 5, 3, 2)

    def source(self, root, **options):
        return dict(format='xtc', path=str(root), topology='alanine-dipeptide-nowater.pdb',
                    files={name: [f'alanine-dipeptide-{i}-250ns-nowater.xtc']
                           for i, name in enumerate(('train', 'validation', 'test'))}, **options)

    def write(self, root):
        topology = md.Topology()
        residue = topology.add_residue('MOL', topology.add_chain())
        topology.add_atom('H', md.element.hydrogen, residue)
        topology.add_atom('O', md.element.oxygen, residue)
        xyz = np.zeros((7, 2, 3), dtype=np.float32)
        xyz[:, 1, 0] = .2
        for i in range(3):
            q = xyz.copy()
            q[:, :, 1] = np.arange(7)[:, None]*.01
            q[:, 1, 0] += np.arange(7)*.001+i*.01
            trajectory = md.Trajectory(q, topology, time=np.arange(7, dtype=np.float32))
            if i == 0:
                trajectory[0].save_pdb(str(root/'alanine-dipeptide-nowater.pdb'))
            trajectory.save_xtc(str(root/f'alanine-dipeptide-{i}-250ns-nowater.xtc'))

    def test_units_centering_and_windows_never_cross_trajectory_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root)
            data = AtomicTrajectories.load(self.source(root))
            torch.testing.assert_close(data.values['q'][0, 0, :, 0], torch.tensor([-1., 1.]), atol=.002, rtol=0)
            torch.testing.assert_close(data.values['q'].mean(-2), torch.zeros(3, 7, 3), atol=1e-6, rtol=0)
            self.assertEqual(data.values['atomic_numbers'][0].tolist(), [1, 8])
            self.assertEqual(data.values['splits'].tolist(), [0, 1, 2])
            self.assertEqual(data.values['metadata']['units']['time'], 'ps')
            self.assertFalse(data.values['metadata']['periodic'])
            self.assertEqual(data.values['metadata']['split_protocol'], 'explicit_file_lists')
            for split in range(3):
                windows = RollingAtomicWindows(data, 4, split=split)
                self.assertEqual(len(windows), 4)
                self.assertTrue(all(i == split for i, _ in windows.indices))
                self.assertEqual(float(windows[0]['h']), 1.)

    def test_window_budget_is_reproducible_and_does_not_change_other_splits(self):
        values = dict(q=torch.zeros(3, 20, 2, 3), times=torch.arange(20.).expand(3, -1),
                      atomic_numbers=torch.tensor([1, 8]), masses=torch.tensor([1., 16.]),
                      mask=torch.ones(2, dtype=torch.bool), group_ids=torch.arange(3), splits=torch.arange(3),
                      metadata=dict(representation='cartesian_positions', units=dict(length='angstrom', time='ps', mass='u')))
        data = AtomicTrajectories(values)
        first = RollingAtomicWindows(data, 4, split=0, max_windows=5, seed=7)
        again = RollingAtomicWindows(data, 4, split=0, max_windows=5, seed=7)
        self.assertEqual(first.indices, again.indices)
        self.assertEqual(len(first), 5)
        self.assertEqual(len(RollingAtomicWindows(data, 4, split=1)), 17)
        with self.assertRaises(ValueError):
            RollingAtomicWindows(data, 4, max_windows=0)

    def test_declared_save_interval_handles_timestamp_resets_in_windows_and_sampling(self):
        from molrelay.atomic_data import load_observed_xtc
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root)
            for i in range(3):
                path = root/f'alanine-dipeptide-{i}-250ns-nowater.xtc'
                traj = md.load_xtc(str(path), top=str(root/'alanine-dipeptide-nowater.pdb'))
                traj.time[:] = [0., 1., 2., 0., 1., 2., 0.]
                traj.save_xtc(str(path), force_overwrite=True)
            source = self.source(root, frame_interval=1.)
            data = AtomicTrajectories.load(source)
            self.assertEqual(data.values['metadata']['timestamp_resets'], [2,2,2])
            self.assertEqual(float(RollingAtomicWindows(data,3,stride=2)[0]['h']), 2.)
            source['files'] = ['alanine-dipeptide-2-250ns-nowater.xtc']
            observed = load_observed_xtc(source,0,2,3,2)
            self.assertEqual(float(observed['h'][0]),2.)
            self.assertEqual(float(observed['base_time']),6.)

    def test_nonuniform_xtc_times_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root)
            path = root/'alanine-dipeptide-1-250ns-nowater.xtc'
            trajectory = md.load_xtc(str(path), top=str(root/'alanine-dipeptide-nowater.pdb'))
            trajectory.time[-1] = 9
            trajectory.save_xtc(str(path), force_overwrite=True)
            with self.assertRaisesRegex(ValueError, 'uniform'):
                AtomicTrajectories.load(self.source(root))

    def test_legacy_checkpoint_resumes_without_window_budget_keys(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            self.write(root)
            data = AtomicTrajectories.load(self.source(root))
            data.save(root/'data.pt')
            settings = Settings()
            recipe = default_recipe()
            recipe['generation'].pop('window_frames')  # Stored before independent training windows.
            recipe['generation']['history_frames'] = 3
            recipe['network'].update(width=16, condition_layers=1, flow_layers=1, heads=4, radial_basis=4)
            experiment = Experiment.from_checkpoint(str(root/'data.pt'), settings, recipe)
            checkpoint = dict(recipe=recipe,
                              settings=asdict(settings), completed_epochs=0, global_step=0,
                              best=float('inf'), model=experiment.model.state_dict())
            fit(experiment, root/'run', settings, checkpoint, dry_run=True)
            self.assertFalse((root/'run').exists())

    def test_reset_time_counters_require_explicit_frame_interval(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root)
            for index in range(3):
                path = root/f'alanine-dipeptide-{index}-250ns-nowater.xtc'
                trajectory = md.load_xtc(str(path), top=str(root/'alanine-dipeptide-nowater.pdb'))
                trajectory.time = np.array([0, 1, 2, 0, 1, 2, 0], dtype=np.float32)
                trajectory.save_xtc(str(path), force_overwrite=True)
            with self.assertRaisesRegex(ValueError, 'uniform'):
                AtomicTrajectories.load(self.source(root))

            data = AtomicTrajectories.load(self.source(root, frame_interval=2.0))
            torch.testing.assert_close(data.values['times'], (torch.arange(7.).double()*2).expand(3, -1))
            self.assertEqual(data.values['metadata']['time_source'], 'declared_frame_interval')

    def test_arbitrary_names_multiple_files_and_repeated_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write(root)
            (root/'alanine-dipeptide-nowater.pdb').rename(root/'molecule.pdb')
            for i in range(3):
                (root/f'alanine-dipeptide-{i}-250ns-nowater.xtc').rename(root/f'replica_{i}.xtc')
            import shutil
            shutil.copyfile(root/'replica_0.xtc', root/'replica_3.xtc')
            source = dict(format='xtc', path=str(root), topology='molecule.pdb',
                          files=dict(train=['replica_3.xtc','replica_1.xtc'],
                                     validation=['replica_2.xtc'], test=['replica_0.xtc']))
            data = AtomicTrajectories.load(source)
            self.assertEqual(data.values['splits'].tolist(), [0,0,1,2])
            self.assertEqual(len(RollingAtomicWindows(data, 4, split=0)), 8)
            self.assertEqual(len(RollingAtomicWindows(data, 4, split=2)), 4)
            source['files']['test']=['./replica_1.xtc']
            with self.assertRaisesRegex(ValueError, 'repeated'):
                AtomicTrajectories.load(source)

    def test_explicit_source_reaches_training_and_inference_entrypoints(self):
        from molrelay.cli import main
        from molrelay.inference import main as infer
        from inference_helpers import read_xyz
        from molrelay._training.configuration import read_config
        import yaml
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            self.write(root)
            source = self.source(root)
            (root/'train.yaml').write_text(yaml.safe_dump(dict(data=source,output='run',generation=dict(history_frames=3),
                network=dict(width=16,condition_layers=1,flow_layers=1,heads=4,radial_basis=4))))
            cfg = read_config(root/'train.yaml')
            main(['check-config','--config',str(root/'train.yaml')])
            experiment = Experiment(cfg['data'], Settings(), dict(network=cfg['network'], generation=cfg['generation']))
            fit(experiment, root/'run', Settings(), dry_run=True)
            torch.save(dict(runtime_version=1,recipe=experiment.recipe(),
                            model=experiment.model.state_dict()),root/'weights.pt')
            for i in (0, 1):
                (root/f'alanine-dipeptide-{i}-250ns-nowater.xtc').unlink()
            source['files'] = {'test': ['alanine-dipeptide-2-250ns-nowater.xtc']}
            (root/'inference.yaml').write_text(yaml.safe_dump(dict(checkpoint='weights.pt',
                data=source,output='sample.xyz',sampling=dict(split='test',start_frame=1,stride=2,
                                                             frames=2,steps=1,method='euler'))))
            infer(['--config',str(root/'inference.yaml')])
            result = read_xyz(root/'sample.xyz')
            self.assertEqual(len(result),2)
            self.assertEqual(result[0][1].shape,(2,3))
            self.assertEqual([float(meta['Time']) for meta, _ in result], [3., 5.])
            (root/'inference.yaml').write_text(yaml.safe_dump(dict(checkpoint='weights.pt',
                data=source, output='warm/sample.xyz', sampling=dict(split='test', start_frame=1, stride=2,
                                                                    observed_frames=2, frames=1, steps=1,
                                                                    method='euler'))))
            infer(['--config', str(root/'inference.yaml')])
            result = read_xyz(root/'warm'/'sample.xyz')
            self.assertEqual([float(meta['Time']) for meta, _ in result], [5.])
            self.assertEqual(result[0][0]['observed_frames'], '2')
            # A tensor containing only observed history needs no split metadata.
            observed = dict(experiment.data.values)
            observed['q'] = observed['q'][2:3, :3]
            observed['times'] = observed['times'][2:3, :3]
            for key in ('atomic_numbers', 'masses', 'mask'):
                observed[key] = observed[key][2:3]
            observed.pop('splits')
            observed.pop('group_ids')
            torch.save(observed, root/'observed.pt')
            (root/'inference.yaml').write_text(yaml.safe_dump(dict(checkpoint='weights.pt',
                data='observed.pt', output='tensor-sample.xyz',
                sampling=dict(frames=1, steps=1, method='euler'))))
            infer(['--config', str(root/'inference.yaml')])
            self.assertTrue((root/'tensor-sample.xyz').is_file())
