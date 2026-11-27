"""Test split isolation, external observations and portable batch output."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr

import numpy as np
import torch
import yaml

from molrelay._training.configuration import read_sample_config, data_source
from molrelay.inference import generate
from molrelay.inference_data import Observations, collate_observations
from molrelay.experiment import Experiment
from molrelay._training.engine import Settings, fit


def payload():
    return dict(q=torch.randn(4, 6, 3, 3)*.1, times=torch.arange(6.).expand(4, -1).clone(),
        atomic_numbers=torch.tensor([8,1,1]), masses=torch.tensor([16.,1.,1.]),
        mask=torch.ones(3,dtype=torch.bool), group_ids=torch.arange(4), splits=torch.tensor([2,0,2,1]),
        metadata=dict(representation='cartesian_positions', units=dict(length='angstrom',time='ps',mass='u')))


from inference_helpers import read_xyz, recorded_rollouts


class InferenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.data=payload(); self.path=self.root/'data.pt'
        torch.save(self.data,self.path)
        self.gen=dict(history_frames=3,stride=1,time_unit='ps')

    def dataset(self, **kwargs):
        return Observations(str(self.path),self.gen,0,**kwargs)

    def test_split_filter_uses_labels_not_position(self):
        d=self.dataset(test_only=True)
        self.assertEqual(d.indices,[0,2]); self.assertEqual(d[1]['trajectory'],2)
        self.assertEqual(len(self.dataset()),1)
        del self.data['splits']; torch.save(self.data,self.path)
        self.assertEqual(len(self.dataset()),1)
        with self.assertRaisesRegex(ValueError,'splits'): self.dataset(test_only=True)
        self.data['splits']=torch.zeros(4,dtype=torch.long);torch.save(self.data,self.path)
        with self.assertRaisesRegex(ValueError,'no test'): self.dataset(test_only=True)

    def test_single_frame_requires_explicit_time(self):
        self.data['q']=self.data['q'][:,:1];self.data['times']=self.data['times'][:,:1]
        del self.data['splits'];torch.save(self.data,self.path)
        with self.assertRaisesRegex(ValueError,'frame_interval'): self.dataset()[0]
        source=dict(format='tensor',path=str(self.path),frame_interval=.5)
        result=Observations(source,self.gen,0)[0]
        self.assertEqual(float(result['h']),.5)
        self.assertEqual(result['q'].shape,(1,3,3))

    def test_future_coordinates_not_consumed(self):
        before=self.dataset()[0]['q'].clone()
        self.data['q'][:,1:]=float('nan');torch.save(self.data,self.path)
        torch.testing.assert_close(self.dataset()[0]['q'],before)

    def test_file_lists_select_test_before_opening_other_files(self):
        np.savez(self.root/'test.npz',q=self.data['q'][0].numpy(),times=np.arange(6.),
                 atomic_numbers=[8,1,1],masses=[16.,1.,1.])
        source=data_source(dict(format='npz_trajectories',path=str(self.root),
            files=dict(train=['missing-train.npz'],validation=['missing-val.npz'],test=['test.npz']),
            metadata=self.data['metadata']),inference=True)
        d=Observations(source,self.gen,0,test_only=True)
        self.assertEqual(len(d),1);self.assertEqual(d[0]['q'].shape,(1,3,3))
        with self.assertRaisesRegex(ValueError,'explicit list'): Observations(source,self.gen,0)
        source['files']=source['files']['test']
        self.assertEqual(len(Observations(source,self.gen,0)),1)
        with self.assertRaisesRegex(ValueError,'files.test'): Observations(source,self.gen,0,test_only=True)

    def test_variable_atom_batch_and_periodic_metadata(self):
        a=self.dataset()[0];b=self.dataset(trajectory=1)[0]
        b={**b,'q':b['q'][:,:2],**{k:b[k][:2] for k in ('atomic_numbers','masses','mask')}}
        a.update(cell=torch.eye(3)*10,pbc=torch.tensor([True,False,True]))
        batch=collate_observations([a,b])
        self.assertEqual(batch['q'].shape,(2,1,3,3));self.assertFalse(batch['mask'][1,2])
        self.assertFalse(batch['pbc'][1].any())

    def setup_run(self, history_frames=3):
        exp=Experiment(str(self.path),Settings(device='cpu'),dict(
            network=dict(width=8,condition_layers=1,flow_layers=1,heads=2,radial_basis=4),
            generation=dict(history_frames=history_frames),
            flow=dict(centering='none')))
        cp=self.root/'best.pt';torch.save(dict(runtime_version=1,model=exp.model.state_dict(),recipe=exp.recipe()),cp)
        return dict(checkpoint=str(cp),data=str(self.path),output=str(self.root/'first.xyz'),
                    sampling=dict(device='cpu',batch_size=2,num_samples=2,frames=3,steps=2,method='euler',seed=2026))

    def run_config(self, config, test=True):
        config = {**config, 'sampling': {**config.get('sampling', {}), 'split': 'test' if test else None}}
        p=self.root/'inference.yaml';p.write_text(yaml.safe_dump(config))
        with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
            return generate(p)

    def test_full_generation_replay_and_no_teacher_forcing(self):
        config=self.setup_run();first=self.run_config(config);frames=read_xyz(first)
        self.assertEqual(len(frames),2*2*3)
        self.assertEqual({f[0]['trajectory'] for f in frames},{'0','2'})
        self.assertEqual({f[0]['sample'] for f in frames},{'0','1'})
        self.assertEqual({f[0]['seed'] for f in frames},{'2026','2027'})
        self.assertEqual([float(f[0]['Time']) for f in frames[:3]],[1.,2.,3.])
        self.assertEqual({f[0]['observed_frames'] for f in frames},{'1'})
        self.assertEqual({f[0]['history_frames'] for f in frames},{'3'})
        self.assertEqual({f[0]['rollout_nfe'] for f in frames},{'6'})
        self.assertEqual({p.suffix for p in self.root.iterdir()},{'.pt','.yaml','.xyz','.json'})
        first_metrics=json.loads((self.root/'metrics.json').read_text())
        errors=[]
        for meta,coords in frames:
            truth=self.data['q'][int(meta['trajectory']),1+int(meta['frame'])].numpy()
            errors.append(np.linalg.norm(coords-truth,axis=-1).mean())
        self.assertAlmostEqual(first_metrics['ADE'],float(np.mean(errors)),places=7)
        self.data['q'][:,1:]=1000.;torch.save(self.data,self.path)
        config['output']=str(self.root/'second/second.xyz');second=self.run_config(config)
        self.assertEqual(first.read_text(),second.read_text())
        second_metrics=json.loads((second.parent/'metrics.json').read_text())
        self.assertGreater(second_metrics['ADE'],first_metrics['ADE'])
        with self.assertRaises(FileExistsError):self.run_config(config)

    def test_md17_generates_29_and_scores_last_20(self):
        self.data['q'] = torch.randn(4, 30, 3, 3)
        self.data['times'] = torch.arange(30.).expand(4, -1)
        self.data['metadata'].update(dataset='MD17', clip_frames=30, benchmark=dict(observed_frames=10, predicted_frames=20))
        torch.save(self.data, self.path)
        settings = Settings(epochs=1, batch_size=2, seed=11)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(settings.seed)
            experiment = Experiment(str(self.path), settings, dict(
                network=dict(width=8, condition_layers=1, flow_layers=1, heads=2, radial_basis=4),
                generation=dict(history_frames=10, max_train_windows=2, max_validation_windows=2),
                flow=dict(reference_scale=.05, local_distance_weight=.5)))
            # Start with a small nonzero field for this single-update interface test.
            with torch.no_grad():
                experiment.model.readout.vector_projection.weight.mul_(.01)
            with redirect_stdout(io.StringIO()):
                fit(experiment, self.root/'run', settings)
        config = dict(checkpoint=str(self.root/'run/best.pt'), data=str(self.path),
                      output=str(self.root/'generated.xyz'),
                      sampling=dict(frames=29, steps=1, num_samples=2, method='euler'))
        with recorded_rollouts() as rollouts:
            path = self.run_config(config)
        frames = read_xyz(path)
        self.assertEqual(len(frames), 2*2*29)
        direct = torch.stack([result['q'] for result in rollouts]).reshape(-1, 3, 3)
        np.testing.assert_allclose([coords for _, coords in frames], direct.numpy(), rtol=0, atol=1e-9)
        self.assertEqual({meta['rollout_nfe'] for meta, _ in frames}, {'29'})
        errors = np.empty((2, 2, 29))
        for meta, coords in frames:
            trajectory, sample, frame = (int(meta[k]) for k in ('trajectory', 'sample', 'frame'))
            target = self.data['q'][trajectory, frame+1].numpy()
            errors[trajectory//2, sample, frame] = np.linalg.norm(coords-target, axis=-1).mean()
        metrics = json.loads((path.parent/'metrics.json').read_text())
        self.assertEqual(metrics['scored_leads'], [10, 29])
        self.assertEqual((metrics['observed_frames'], metrics['history_frames']), (1, 10))
        self.assertEqual(metrics['nfe'], 58)
        np.testing.assert_allclose(metrics['per_lead_error'], errors.mean((0, 1)), atol=1e-7)
        ade, fde = errors[..., 9:].mean(-1), errors[..., -1]
        for name, value in dict(ADE=ade.mean(), FDE=fde.mean(), minADE=ade.min(1).mean(),
                                minFDE=fde.min(1).mean()).items():
            self.assertAlmostEqual(metrics[name], value, places=6)
        self.data['metadata']['dataset'] = 'other'
        torch.save(self.data, self.path)
        config['output'] = str(self.root/'generic'/'sample.xyz')
        generic_path = self.run_config(config)
        generic = json.loads((generic_path.parent/'metrics.json').read_text())
        self.assertEqual(generic['scored_leads'], [1, 29])
        self.assertAlmostEqual(generic['ADE'], errors.mean(), places=6)

    def test_md17_ten_observations_respect_checkpoint_history_and_forecast_times(self):
        self.data['q'] = torch.randn(4, 30, 3, 3, generator=torch.Generator().manual_seed(11))*.1
        self.data['times'] = torch.arange(30., dtype=torch.float64).expand(4, -1) * 5
        self.data['metadata'].update(dataset='MD17')
        torch.save(self.data, self.path)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            config = self.setup_run(history_frames=8)
        checkpoint = torch.load(config['checkpoint'], weights_only=True)
        checkpoint['model']['readout.vector_projection.weight'].mul_(.01)
        torch.save(checkpoint, config['checkpoint'])
        config['sampling'].update(observed_frames=10, frames=20, steps=1, num_samples=1)
        path = self.run_config(config)
        frames = read_xyz(path)
        self.assertEqual(len(frames), 40)
        self.assertEqual([float(meta['Time']) for meta, _ in frames[:20]], list(range(50, 150, 5)))
        self.assertEqual({meta['observed_frames'] for meta, _ in frames}, {'10'})
        metrics = json.loads((path.parent/'metrics.json').read_text())
        self.assertEqual((metrics['observed_frames'], metrics['history_frames']), (10, 8))
        self.assertEqual(metrics['scored_leads'], [1, 20])
        errors = np.array([
            np.linalg.norm(coords-self.data['q'][int(meta['trajectory']), 10+int(meta['frame'])].numpy(),
                           axis=-1).mean()
            for meta, coords in frames
        ]).reshape(2, 20)
        self.assertAlmostEqual(metrics['ADE'], float(errors.mean()), places=6)
        self.assertAlmostEqual(metrics['FDE'], float(errors[:, -1].mean()), places=6)

        config['output'] = str(self.root/'truncated'/'trajectory.xyz')
        config['sampling'].update(start_frame=2, observed_frames=8)
        truncated = read_xyz(self.run_config(config))
        np.testing.assert_array_equal([coords for _, coords in frames], [coords for _, coords in truncated])

    def test_external_one_frame_end_to_end(self):
        config=self.setup_run(history_frames=4)
        self.data['q']=self.data['q'][:1,:1];self.data['times']=self.data['times'][:1,:1]
        for key in ('splits','group_ids'):self.data.pop(key)
        torch.save(self.data,self.path)
        config['data']=dict(format='tensor',path=str(self.path),frame_interval=2.)
        result=self.run_config(config,test=False)
        self.assertEqual(len(read_xyz(result)),6)
        self.assertFalse((self.root/'metrics.json').exists())

    def test_config_defaults_and_removed_options(self):
        config=self.setup_run();config['sampling']={}
        path=self.root/'config.yaml';path.write_text(yaml.safe_dump(config));c=read_sample_config(path)
        self.assertEqual((c['batch_size'],c['num_samples'],c['seed'],c['observed_frames']),(32,1,2026,1))
        for key,value in [('batch_size',0),('num_samples',True),('trajectory',-1),('stride',0),('split','train'),
                          ('observed_frames',0),('observed_frames',True)]:
            config['sampling']={key:value};path.write_text(yaml.safe_dump(config))
            with self.assertRaises(ValueError): read_sample_config(path)

    def test_sampling_rejects_async_and_checkpoint_only_settings(self):
        config = dict(checkpoint='weights.pt', data='data.pt', output='output.xyz')
        path = self.root/'inference.yaml'
        for key, value in (('ar_step', 1), ('window_frames', 5), ('history_frames', 4)):
            path.write_text(yaml.safe_dump({**config, 'sampling': {key: value}}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                read_sample_config(path)

    def test_missing_reference_rejected_but_inference_still_runs(self):
        config=self.setup_run()
        self.data['frame_lengths']=torch.full((4,),2,dtype=torch.long)
        torch.save(self.data,self.path)
        with self.assertRaisesRegex(ValueError,'future reference'):
            self.run_config(config)
        self.assertFalse((self.root/'metrics.json').exists())
        config['output']=str(self.root/'observations.xyz')
        self.assertTrue(self.run_config(config,test=False).exists())

    def test_rejects_time_gap_between_seed_and_targets(self):
        times = torch.tensor([10000., 10000.01, 10000.08, 10000.09, 10000.10, 10000.11], dtype=torch.float64)
        self.data['times'] = times.expand(4, -1)
        torch.save(self.data, self.path)
        observations = Observations(str(self.path), self.gen, 1, test_only=True, target_frames=2)
        with self.assertRaisesRegex(ValueError, 'reference times'):
            observations[0]

    def test_stride_override_in_test_and_extrapolation(self):
        config=self.setup_run()
        checkpoint=torch.load(config['checkpoint'],weights_only=True)
        checkpoint['frame_intervals']=[1.]
        torch.save(checkpoint,config['checkpoint'])
        config['sampling'].update(start_frame=1,stride=2,frames=1,num_samples=1)
        with self.assertWarnsRegex(UserWarning,'outside checkpoint training lag range'):
            result=self.run_config(config)
        frames=read_xyz(result)
        self.assertEqual(len(frames),2)
        self.assertTrue(all(float(meta['Time'])==3. for meta,_ in frames))
        metrics=json.loads((result.parent/'metrics.json').read_text())
        self.assertEqual(metrics['stride'],2)
        self.assertEqual(metrics['observed_frames'],1)
        self.assertEqual(metrics['history_frames'],3)
        errors=[np.linalg.norm(coords-self.data['q'][int(meta['trajectory']),3].numpy(),axis=-1).mean()
                for meta,coords in frames]
        self.assertAlmostEqual(metrics['ADE'],float(np.mean(errors)),places=7)
        config['output']=str(self.root/'extrapolation.xyz')
        config['sampling']['trajectory']=1
        result=self.run_config(config,test=False)
        frames=read_xyz(result)
        self.assertEqual(len(frames),1)
        self.assertEqual(frames[0][0]['trajectory'],'1')
        self.assertEqual(float(frames[0][0]['Time']),3.)
        config['sampling']['start_frame']=6
        config['output']=str(self.root/'invalid.xyz')
        with self.assertRaisesRegex(ValueError,'insufficient frames'):self.run_config(config,test=False)

    def test_one_coordinate_history_is_one_trajectory(self):
        config=self.setup_run()
        del self.data['splits']
        self.data['q']=self.data['q'][0]  # [time, atom, xyz]
        self.data['times']=self.data['times'][0]
        torch.save(self.data,self.path)
        frames=read_xyz(self.run_config(config,test=False))
        self.assertEqual(len(frames),6)  # 2 repetitions x 3 future frames
        self.assertEqual({meta['trajectory'] for meta,_ in frames},{'0'})

    def test_entrypoints_help(self):
        repo=Path(__file__).resolve().parents[1]
        for script in ('inference.py',):
            result=subprocess.run([sys.executable,str(repo/script),'--help'],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr);self.assertIn('--config',result.stdout)
