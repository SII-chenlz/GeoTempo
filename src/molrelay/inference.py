"""Trajectory generation with optional evaluation on the test split."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ._training.configuration import read_sample_config
from .atomic_flow import atomic_rollout, center_coordinates
from .forecast_metrics import ForecastMetrics
from .checkpoint import load_model
from .inference_data import Observations, collate_observations
from .trajectory_io import write_xyz_frames


def generate(config_path):
    args = argparse.Namespace(**read_sample_config(config_path))
    test_only = args.split == 'test'
    output = Path(args.output)
    geometric = isinstance(args.data, dict) and args.data['format'] == 'geometric_npz'
    suffix = '.npz' if geometric else '.xyz'
    if output.suffix != suffix:
        raise ValueError(f'output must be a {suffix} trajectory file')
    if output.exists():
        raise FileExistsError(f'output already exists: {output}')
    metrics_path = output.parent/'metrics.json'
    if test_only and not geometric and metrics_path.exists():
        raise FileExistsError(f'metrics already exist: {metrics_path}; choose a new output directory')
    torch.set_num_threads(1)
    model, flow, gen = load_model(args.checkpoint, device=args.device, weights=args.weights)
    coordinate_dim = gen.get("coordinate_dim")
    history_frames = gen['history_frames']
    sampling = dict(observed_frames=args.observed_frames, steps=args.steps, method=args.method)
    training_lags = gen.get('training_lag_range') or [gen['stride'], gen['stride']]
    gen = dict(gen)
    if args.stride is not None:
        gen['stride'] = args.stride
    dtype = next(model.parameters()).dtype
    observations = Observations(args.data, gen, args.start_frame, observed_frames=args.observed_frames, test_only=test_only,
                                target_frames=args.frames if test_only and not geometric else None,
                                trajectory=args.trajectory)
    loader = DataLoader(observations, batch_size=args.batch_size, shuffle=False, collate_fn=collate_observations)
    stored = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    intervals = stored.get('frame_intervals')
    del stored
    total = len(observations)*args.num_samples*args.frames
    print(f'{"Test" if test_only else "Inference"} | trajectories={len(observations)} | '
          f'samples={args.num_samples} | future_frames={args.frames} | batch={args.batch_size}', flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    before = time.perf_counter()
    metrics = ForecastMetrics(len(observations), args.num_samples, args.frames) if test_only and not geometric else None
    if geometric:
        nodes = observations.values['q'].shape[2]
        forecasts = torch.empty(len(observations), args.num_samples, args.frames, nodes, coordinate_dim, dtype=dtype)
    reported_extrapolation = False
    nfe = 0
    physical_lags = set()
    trajectory_stream = nullcontext() if geometric else output.open('x')
    with trajectory_stream as handle, tqdm(total=total, desc='Generating', unit='frame', mininterval=1.) as progress:
        for repetition in range(args.num_samples):
            case_start = 0
            seed = args.seed+repetition
            generator = torch.Generator(device=args.device).manual_seed(seed)
            for batch in loader:
                items = batch.pop('items')
                batch = {key: value.to(args.device, dtype if value.is_floating_point() else value.dtype)
                         for key, value in batch.items()}
                if intervals is not None:
                    ratios = batch['h'][:, None]/batch['h'].new_tensor(intervals)[None]
                    lo, hi = training_lags
                    allowed = (ratios >= lo-1e-5) & (ratios <= hi+1e-5) & torch.isclose(ratios, ratios.round(), rtol=1e-5, atol=1e-9)
                    if not allowed.any(-1).all() and not reported_extrapolation:
                        warnings.warn('input physical interval is outside checkpoint training lag range; '
                                      'generating at the requested interval as temporal extrapolation', UserWarning)
                        reported_extrapolation = True
                result = atomic_rollout(model, batch['q'], batch['atomic_numbers'], batch['masses'], batch['mask'],
                    batch['h'], args.frames, config=flow, steps=args.steps, method=args.method,
                    history_frames=history_frames, cuda_graph=args.cuda_graph,
                    cell=batch.get('cell'), pbc=batch.get('pbc'), generator=generator, use_cache=not args.no_cache,
                    on_progress=lambda frames: progress.update(frames*len(items)), coordinate_dim=coordinate_dim)
                generated = result['q'].cpu()
                nfe += result['nfe']
                if geometric:
                    forecasts[case_start:case_start+len(items), repetition] = generated[..., :coordinate_dim]
                    case_start += len(items)
                    continue
                if metrics is not None:
                    target = torch.zeros_like(generated, dtype=torch.float64)
                    valid = batch['mask'].cpu()
                    for i, item in enumerate(items):
                        target[i, :, :len(item['mask'])] = item['target'].double()
                    if flow.centering == 'geometric_per_frame':
                        target = center_coordinates(target, valid)
                    metrics.update(list(range(case_start, case_start+len(items))), repetition,
                                   generated, target, valid)
                case_start += len(items)
                for i, item in enumerate(items):
                    n = len(item['mask'])
                    times = item['base_time']+item['h']*torch.arange(1, args.frames+1, dtype=torch.float64)
                    h = float(item['h'])
                    physical_lags.add(h)
                    write_xyz_frames(handle, generated[i, :, :n][:, item['mask']],
                        item['atomic_numbers'][item['mask']], times=times, time_unit=item['units']['time'],
                        trajectory=item['trajectory'], sample=repetition, seed=seed, source=item['source'],
                        start_frame=args.start_frame, history_frames=history_frames, stride=gen['stride'],
                        cell=item.get('cell'), pbc=item.get('pbc'),
                        sampling=dict(**sampling, h=h, rollout_nfe=result['nfe']))
                handle.flush()
    if geometric:
        indices = observations.indices
        last = args.start_frame + (args.observed_frames - 1) * gen['stride']
        retained = min(args.observed_frames, history_frames)
        with NamedTemporaryFile(dir=output.parent) as handle:
            np.savez(handle, q=forecasts.numpy(), mask=observations.values['mask'][indices].numpy(),
                     trajectory=np.asarray(indices), seeds=np.arange(args.seed, args.seed+args.num_samples),
                     frame_index=last+gen['stride']*np.arange(1, args.frames+1),
                     observed_frame_index=last-gen['stride']*np.arange(retained-1, -1, -1),
                     frame_interval=observations.values['frame_intervals'][indices].numpy())
            handle.flush()
            os.link(handle.name, output)
    score = ''
    if metrics is not None:
        first_lead = 11-args.observed_frames if observations.is_md17_benchmark() else 1
        summary = dict(**metrics.summary(first_lead), test_cases=len(observations), num_samples=args.num_samples,
                       future_frames=args.frames, history_frames=history_frames, stride=gen['stride'],
                       start_frame=args.start_frame, centering=flow.centering,
                       **sampling, physical_lags=sorted(physical_lags), time_unit=gen['time_unit'],
                       nfe=nfe,
                       seeds=list(range(args.seed, args.seed+args.num_samples)))
        with metrics_path.open('x') as handle:
            json.dump(summary, handle, indent=2, allow_nan=False)
            handle.write('\n')
        score = f'ADE={summary["ADE"]:.8f} Å | FDE={summary["FDE"]:.8f} Å | '
    print(f'Complete | {score}trajectories={len(observations)} | frames={total} | '
          f'seconds={time.perf_counter()-before:.1f} | output={output}', flush=True)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='inference.yaml')
    args = parser.parse_args(argv)
    return generate(args.config)
