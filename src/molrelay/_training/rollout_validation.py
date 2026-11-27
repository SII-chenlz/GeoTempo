"""Score paired EMA forecasts on a fixed prefix of every validation trajectory."""

import torch

from ..atomic_data import AtomicWindow, load_atomic_window
from ..atomic_flow import atomic_rollout, center_coordinates
from ..forecast_metrics import per_frame_position_error
from ..inference_data import collate_observations
from . import distributed


class RolloutValidation:
    def __init__(self, data, generation, flow, settings):
        self.data, self.generation, self.flow, self.settings = data, generation, flow, settings
        self.options = settings.checkpoint_rollout
        self.observed_frames = self.options.observed_frames or generation['history_frames']
        self.length = self.observed_frames + self.options.frames
        self.stride = generation['stride']
        self.indices = torch.where(data['splits'] == 1)[0].tolist()
        if not self.indices:
            raise ValueError('checkpoint rollout requires validation trajectories')
        lengths = data.get('frame_lengths')
        required = (self.length-1)*self.stride+1
        for index in self.indices:
            available = int(lengths[index]) if lengths is not None else data['q'].shape[1]
            if available < required:
                raise ValueError(f'checkpoint rollout requires {required} frames at stride {self.stride}, '
                                 f'but validation trajectory {index} has {available}')

    def __len__(self):
        return len(self.indices)

    @torch.no_grad()
    def evaluate(self, model):
        rank, world = distributed.rank(), distributed.world_size()
        device, dtype = self.settings.device, getattr(torch, self.settings.dtype)
        generator = torch.Generator(device=device).manual_seed(self.settings.seed+200003+1000003*rank)
        ade_total = fde_total = 0.
        for start in range(0, len(self), self.settings.batch_size):
            stop = min(start+self.settings.batch_size, len(self))
            indices = self.indices[start+rank:stop:world]
            ade, fde, completed = self._score_batch(model, indices, generator, device, dtype)
            # Every rank participates, including ranks without clips in the final batch.
            ade, completed = distributed.global_totals(ade, completed, device)
            if completed != (stop-start)*self.options.num_samples:
                return None
            fde, _ = distributed.global_totals(fde, 0, device)
            ade_total += ade
            fde_total += fde
        count = len(self)*self.options.num_samples
        return ade_total/count, fde_total/count

    def _score_batch(self, model, indices, generator, device, dtype):
        if not indices:
            return 0., 0., 0
        items = [load_atomic_window(self.data, self.length, AtomicWindow(index, 0, self.stride), compact=True)
                 for index in indices]
        batch = collate_observations(items)
        del batch['items']
        q = batch.pop('q')
        observed = q[:, :self.observed_frames].to(device=device, dtype=dtype)
        target = q[:, self.observed_frames:].double()
        mask = batch['mask']
        if self.flow.centering == 'geometric_per_frame':
            target = center_coordinates(target, mask)
        batch = {key: value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype)
                 for key, value in batch.items()}
        ade = fde = 0.
        for _ in range(self.options.num_samples):
            try:
                result = atomic_rollout(model, observed, batch['atomic_numbers'], batch['masses'],
                                        batch['mask'], batch['h'], self.options.frames,
                                        config=self.flow, steps=self.options.steps, method=self.options.method,
                                        history_frames=self.generation['history_frames'], generator=generator,
                                        cell=batch.get('cell'), pbc=batch.get('pbc'),
                                        coordinate_dim=self.generation.get('coordinate_dim'))
            except FloatingPointError:
                return 0., 0., 0
            errors = per_frame_position_error(result['q'].cpu(), target, mask)
            ade += errors.mean(-1).sum().item()
            fde += errors[:, -1].sum().item()
        return ade, fde, len(indices)*self.options.num_samples
