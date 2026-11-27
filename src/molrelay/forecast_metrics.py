"""Position forecast errors, computed after generation without alignment."""
import torch


def per_frame_position_error(predicted, target, mask):
    if predicted.shape != target.shape or predicted.ndim != 4 or predicted.shape[-1] != 3:
        raise ValueError('matching predictions and targets [cases, frames, atoms, 3] required')
    if mask.shape != (predicted.shape[0], predicted.shape[2]) or not mask.any(-1).all():
        raise ValueError('a nonempty valid-atom mask is required for every case')
    distance = (predicted.double()-target.double()).norm(dim=-1)
    distance = distance.masked_fill(~mask[:, None], 0)
    if not torch.isfinite(distance).all():
        raise ValueError('nonfinite forecast or reference coordinates')
    return distance.sum(-1)/mask.sum(-1)[:, None]


class ForecastMetrics:
    def __init__(self, cases, samples, frames):
        self.errors = torch.full((cases, samples, frames), float('nan'), dtype=torch.float64)

    def update(self, indices, sample, predicted, target, mask):
        per_frame = per_frame_position_error(predicted, target, mask)
        if per_frame.shape != (len(indices), self.errors.shape[-1]):
            raise ValueError('forecast length does not match requested metrics')
        self.errors[indices, sample] = per_frame.cpu()

    def summary(self, first_lead=1):
        if not torch.isfinite(self.errors).all():
            raise ValueError('incomplete test predictions; cannot report test metrics')
        if not 1 <= first_lead <= self.errors.shape[-1]:
            raise ValueError('scored leads must lie within the forecast')
        scored = self.errors[..., first_lead-1:]
        ade, fde = scored.mean(-1), scored[..., -1]
        return dict(ADE=ade.mean().item(), FDE=fde.mean().item(),
                    minADE=ade.min(-1).values.mean().item(), minFDE=fde.min(-1).values.mean().item(),
                    scored_leads=[first_lead, self.errors.shape[-1]],
                    per_lead_error=self.errors.mean((0, 1)).tolist(),
                    unit='angstrom', aggregation='mean over atoms, forecast times, independent samples and test cases',
                    coordinate_alignment='none')
