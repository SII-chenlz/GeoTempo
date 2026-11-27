"""Physical lag sampling and unequal ordered partition boundaries."""
import tempfile
import math
from pathlib import Path
import unittest
import numpy as np
import torch
from molrelay.atomic_data import AtomicTrajectories, RollingAtomicWindows
from molrelay.atomic_flow import validate_generation


class RandomLagTests(unittest.TestCase):
    def source(self, root):
        for name,n,start in (('train',20,0),('validation',14,20),('test',25,34)):
            q=np.zeros((n,2,3),dtype=np.float32)
            q[:,0,0]=np.arange(n)
            q[:,1,0]=-np.arange(n)
            np.savez(root/f'{name}.npz',q=q,times=np.arange(start,start+n,dtype=np.float64),atomic_numbers=[1,8],masses=[1.,16.])
        return dict(format='npz_trajectories',path=str(root),files={s:[f'{s}.npz'] for s in ('train','validation','test')},metadata=dict(representation='cartesian_positions',units=dict(length='angstrom',time='ps',mass='u'),periodic=False,centering='geometric_per_frame'))

    def test_npz_partitions_random_lags_and_stable_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            data=AtomicTrajectories.load(self.source(Path(tmp)))
            self.assertEqual(data.values['frame_lengths'].tolist(),[20,14,25])
            train=RollingAtomicWindows(data,3,2,0,lag_range=[1,4])
            val=RollingAtomicWindows(data,3,2,1,lag_range=[1,4],seed=7)
            self.assertEqual(len(train),12)
            self.assertEqual(len(val),6)
            seen=set()
            for _ in range(60):
                x=train[len(train)-1]
                seen.add(int(x['h']))
                self.assertEqual(float(x['q'][1,0,0]-x['q'][0,0,0]),float(x['h']))
                self.assertLessEqual(float(x['q'][-1,0,0]),19)
            self.assertEqual(seen,{1,2,3,4})
            first=val[0]
            torch.rand(100)
            self.assertEqual(float(first['h']),float(val[0]['h']))
            self.assertTrue(torch.equal(first['q'],val[0]['q']))

    def test_random_lag_checkpoint_samples_supported_fixed_interval(self):
        from molrelay.experiment import Experiment, default_recipe
        from molrelay._training.engine import Settings
        from molrelay.inference import main
        from inference_helpers import read_xyz
        import yaml
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=self.source(root)
            recipe=default_recipe()
            recipe['network'].update(width=8,condition_layers=1,flow_layers=1,heads=2,radial_basis=4)
            recipe['generation'].update(window_frames=3,history_frames=2,stride=2,training_lag_range=[1,4],train_samples_per_epoch=17)
            experiment=Experiment(source,Settings(),recipe)
            checkpoint=root/'weights.pt'
            torch.save(dict(runtime_version=1,recipe=experiment.recipe(),model=experiment.model.state_dict()),checkpoint)
            # Inference depends only on the declared observation file, not training files.
            (root/'train.npz').unlink()
            (root/'validation.npz').unlink()
            source['files']=['test.npz']
            config=root/'inference.yaml'
            config.write_text(yaml.safe_dump(dict(checkpoint=str(checkpoint),data=source,output=str(root/'sample.xyz'),sampling=dict(frames=2,steps=1,method='euler'))))
            main(['--config',str(config)])
            result=read_xyz(root/'sample.xyz')
            self.assertEqual(len(result),2)
            self.assertEqual(result[0][1].shape,(2,3))
            self.assertEqual(float(result[1][0]['Time'])-float(result[0][0]['Time']),2.)
            self.assertTrue(all(np.isfinite(q).all() for _,q in result))

    def test_lag_range_validation(self):
        gen=dict(representation='atomic_positions',history_frames=2,stride=2,time_unit='ps')
        validate_generation(dict(gen,training_lag_range=[1,4]))
        for value in ([4,1],[0,4],[1.,4],[1],True):
            with self.assertRaises(ValueError):
                validate_generation(dict(gen,training_lag_range=value))

    def test_exact_training_sample_count_validation(self):
        gen=dict(representation='atomic_positions',history_frames=2,
                 stride=2,time_unit='ps')
        for value in (None, 1, 50000):
            with self.subTest(value=value):
                validate_generation(dict(gen,train_samples_per_epoch=value))
        for value in (0, -1, True, 5.0, '5'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'train_samples_per_epoch'):
                validate_generation(dict(gen,train_samples_per_epoch=value))
        with self.assertRaisesRegex(ValueError, 'max_train_windows'):
            validate_generation(dict(gen,train_samples_per_epoch=50000,max_train_windows=50000))
        validate_generation(dict(gen,train_samples_per_epoch=None,max_train_windows=5))

    def test_integer_log_uniform_sampling_matches_log_bin_probabilities(self):
        with tempfile.TemporaryDirectory() as tmp:
            data=AtomicTrajectories.load(self.source(Path(tmp)))
            train=RollingAtomicWindows(data,3,1,0,lag_range=[1,4])
            torch.manual_seed(43)
            lags=torch.tensor([int(train[0]['h']) for _ in range(12000)])
            actual=torch.bincount(lags,minlength=5)[1:].double()/len(lags)
            expected=torch.tensor([math.log(2),math.log(1.5),math.log(4/3),math.log(1.25)],dtype=torch.float64)/math.log(5)
            torch.testing.assert_close(actual,expected,atol=.015,rtol=0)
            self.assertEqual(set(lags.tolist()),{1,2,3,4})

    def test_log_uniform_nonunit_lower_bound_equal_bounds_and_validation_reproducibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            data=AtomicTrajectories.load(self.source(Path(tmp)))
            for bounds in ([2,4],[3,3]):
                train=RollingAtomicWindows(data,2,1,0,lag_range=bounds)
                torch.manual_seed(51)
                lags=[int(train[len(train)-1]['h']) for _ in range(100)]
                self.assertEqual(set(lags),set(range(bounds[0],bounds[1]+1)))
                val=RollingAtomicWindows(data,2,1,1,lag_range=bounds,seed=9)
                before=[val[i] for i in range(len(val))]
                torch.rand(100)
                for i,item in enumerate(before):
                    torch.testing.assert_close(item['q'],val[i]['q'],atol=0,rtol=0)
                    self.assertEqual(float(item['h']),float(val[i]['h']))

    def test_log_uniform_recipe_records_rule_and_rejects_uniform_resume(self):
        from copy import deepcopy
        from molrelay.experiment import Experiment
        from molrelay._training.engine import Settings,fit
        with tempfile.TemporaryDirectory() as tmp:
            data=self.source(Path(tmp))
            recipe=dict(network=dict(width=8,condition_layers=1,flow_layers=1,heads=2,radial_basis=4),
                        generation=dict(history_frames=2,training_lag_range=[1,4]))
            experiment=Experiment(data,Settings(),recipe)
            recorded=experiment.recipe()
            self.assertEqual(recorded['generation']['training_lag_sampling'],'log_uniform_floor')
            self.assertEqual(Experiment(data,Settings(),recorded).recipe(),recorded)
            old=deepcopy(recorded)
            del old['generation']['training_lag_sampling']
            with self.assertRaisesRegex(ValueError,'recipe differ'):
                fit(experiment,Path(tmp)/'run',Settings(),checkpoint=dict(recipe=old),dry_run=True)
            with self.assertRaises(ValueError):
                validate_generation({**recorded['generation'],'training_lag_sampling':'uniform'})

if __name__=='__main__':
    unittest.main()
