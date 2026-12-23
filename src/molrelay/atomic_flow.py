"""Linear conditional coordinate paths and cached autoregressive generation."""

from dataclasses import dataclass
import math

import torch

from .local_geometry import local_distance_loss


@dataclass
class AtomicFlowConfig:
    reference_scale: float = 1.0
    history_translation_noise: float = 0.05
    history_clean_probability: float = 0.25
    centering: str = "none"
    local_distance_weight: float = 0.0
    local_distance_min_time: float = 0.5
    local_distance_cutoff: float = 3.5
    noise_protocol: str = "completed_frame"

    def __post_init__(self):
        if self.noise_protocol not in ("completed_frame", "legacy_serial"):
            raise ValueError("unknown flow noise_protocol")
        if (not all(math.isfinite(x) for x in (self.reference_scale, self.history_translation_noise, self.history_clean_probability))
                or self.reference_scale <= 0 or self.history_translation_noise < 0 or not 0 <= self.history_clean_probability <= 1):
            raise ValueError("invalid reference or history-noise settings")
        if self.centering not in ("none", "geometric_per_frame"):
            raise ValueError("centering must be none or geometric_per_frame")
        if (not math.isfinite(self.local_distance_weight) or self.local_distance_weight < 0
                or not math.isfinite(self.local_distance_min_time) or not 0 <= self.local_distance_min_time < 1):
            raise ValueError('local distance weight must be nonnegative and min_time in [0,1)')
        if not math.isfinite(self.local_distance_cutoff) or self.local_distance_cutoff <= 0:
            raise ValueError('local distance cutoff must be a finite positive length in angstrom')


def center_coordinates(q, mask=None):
    """Project each frame onto zero geometric mean over its valid atoms."""
    if mask is None:
        return q-q.mean(-2, keepdim=True)
    valid = mask.reshape(q.shape[0], *([1]*(q.ndim-3)), q.shape[-2], 1)
    total = torch.where(valid, q, 0).sum(-2, keepdim=True)
    center = total/valid.sum(-2, keepdim=True).clamp_min(1)
    return torch.where(valid, q-center, 0)


def _in_plane(q):
    return torch.nn.functional.pad(q[..., :2], (0, 1))


def _coordinate_noise(q, generator, mask, coordinate_dim):
    if coordinate_dim is None:
        # Preserve the shape and order of the molecular checkpoint RNG draws.
        return torch.randn(q.shape, device=q.device, dtype=q.dtype, generator=generator)
    if mask is None:
        noise = torch.randn((*q.shape[:-1], coordinate_dim), device=q.device, dtype=q.dtype, generator=generator)
    else:
        valid = mask[:, None].expand(q.shape[:-1]) if q.ndim == 4 else mask
        noise = q.new_zeros((*q.shape[:-1], coordinate_dim))
        noise[valid] = torch.randn((int(valid.sum()), coordinate_dim), device=q.device,
                                   dtype=q.dtype, generator=generator)
    return _in_plane(noise) if coordinate_dim == 2 else noise


def _draw_history_noise(q, generator, *, mask=None, coordinate_dim=None):
    shape = (*q.shape[:2], 1, 1)
    level = torch.rand(shape, device=q.device, dtype=q.dtype, generator=generator)
    clean_draw = torch.rand(shape, device=q.device, dtype=q.dtype, generator=generator)
    noise = _coordinate_noise(q, generator, mask, coordinate_dim)
    return level, clean_draw, noise


def perturb(q, config, generator=None, *, mask=None, coordinate_dim=None):
    level, clean_draw, noise = _draw_history_noise(q, generator, mask=mask, coordinate_dim=coordinate_dim)
    clean = clean_draw < config.history_clean_probability
    result = q+config.history_translation_noise*level*(~clean)*noise
    return center_coordinates(result, mask) if config.centering == "geometric_per_frame" else result


def source(anchor, config, generator=None, *, mask=None, coordinate_dim=None):
    result = anchor+config.reference_scale*_coordinate_noise(anchor, generator, mask, coordinate_dim)
    return center_coordinates(result, mask) if config.centering == "geometric_per_frame" else result


def predict_window_prefixes(model, batch, condition, noisy, clocks, history_frames):
    """Predict all next frames, re-encoding each distinct retained history after eviction."""
    batch_size, targets = noisy.shape[:2]
    width = min(history_frames, targets)
    groups = targets - width + 1

    def pack(x):
        return x.unfold(1, width, 1).movedim(-1, 2).flatten(0, 1)

    def repeat(x):
        return x.repeat_interleave(groups, dim=0)

    numbers, masses, mask, h = (batch[key] for key in ("atomic_numbers", "masses", "mask", "h"))
    cell, pbc = batch.get("cell"), batch.get("pbc")
    if groups > 1:
        condition, noisy, clocks = pack(condition), pack(noisy), pack(clocks)
        numbers, masses, mask, h = map(repeat, (numbers, masses, mask, h))
        if cell is not None:
            cell = repeat(cell.expand(batch_size, 3, 3))
        if pbc is not None:
            pbc = repeat(pbc.expand(batch_size, 3))

    cache = model.encode_history(condition, numbers, masses, mask, h, cell, pbc)
    fields = model.predict_prefixes_cached(noisy, clocks, cache)
    if groups == 1:
        return fields
    # The first history supplies every growing prefix; each slide contributes one new target.
    fields = fields.unflatten(0, (batch_size, groups))
    return torch.cat((fields[:, 0], fields[:, 1:, -1]), dim=1)


def prefix_flow_loss(model, batch, history_frames, config=None, generator=None, *, coordinate_dim=None):
    """Average the next-frame objectives over all target positions in the training clip."""
    config = config or AtomicFlowConfig()
    if model.centering != config.centering:
        raise ValueError("model and flow centering settings differ")
    q, mask = batch["q"], batch["mask"]
    if type(history_frames) is not int or history_frames < 1:
        raise ValueError("history_frames must be a positive integer")
    if q.ndim != 4 or q.shape[1] < 2 or q.shape[-1] != 3:
        raise ValueError("prefix training requires at least two coordinate frames [B,window_frames,N,3]")
    if config.centering == "geometric_per_frame":
        q = center_coordinates(q, mask)

    if coordinate_dim == 2:
        if batch.get("cell") is not None or batch.get("pbc") is not None:
            raise ValueError("planar flow does not use a periodic cell")
        q = _in_plane(q)

    condition = perturb(q[:, :-1], config, generator, mask=mask, coordinate_dim=coordinate_dim)
    anchors = condition if config.noise_protocol == "legacy_serial" else q[:, :-1]
    reference = source(anchors, config, generator, mask=mask, coordinate_dim=coordinate_dim)
    target = q[:, 1:]
    clocks = torch.rand(target.shape[:2], device=q.device, dtype=q.dtype, generator=generator)
    noisy = torch.lerp(reference, target, clocks[..., None, None])
    prediction = predict_window_prefixes(model, batch, condition, noisy, clocks, history_frames)

    scale = model.config.length_scale
    if coordinate_dim == 2:
        prediction = _in_plane(prediction)
    weight = (coordinate_dim or 3) * target.shape[1] * int(mask.sum())
    error = (prediction - (target - reference)) / scale
    fm = torch.where(mask[:, None, :, None], error, 0).square().sum() / max(weight, 1)
    parts = {"position_mse": fm.detach()}
    if not config.local_distance_weight:
        return fm, weight, parts
    endpoint = noisy + (1 - clocks[..., None, None]) * prediction
    local = local_distance_loss(endpoint, target, clocks, mask, config.local_distance_min_time,
                                scale, config.local_distance_cutoff, cell=batch.get("cell"), pbc=batch.get("pbc"))
    weighted = config.local_distance_weight * local
    total = fm + weighted
    parts.update(fm_loss=fm.detach(), local_distance_loss=local.detach(),
                 weighted_local_distance_loss=weighted.detach(), total_loss=total.detach())
    return total, weight, parts


@torch.no_grad()
def atomic_rollout(model, history, atomic_numbers, masses, mask, h, frames, *, config=None, steps=16,
                   method="midpoint", history_frames=8, cell=None, pbc=None, generator=None,
                   use_cache=True, on_progress=None, coordinate_dim=None, cuda_graph=False):
    """Integrate each target against its unperturbed window of completed frames."""
    if model.training:
        raise ValueError("set model.eval() before sampling")
    if history.ndim != 4 or history.shape[1] < 1 or history.shape[-1] != 3:
        raise ValueError("generation requires nonempty initial history [B,H,N,3]")
    if type(frames) is not int or frames < 1:
        raise ValueError("frames must be a positive integer")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if type(history_frames) is not int or history_frames < 1:
        raise ValueError("history_frames must be a positive integer")
    if method not in ("euler", "midpoint"):
        raise ValueError("use euler or midpoint integration")
    config = config or AtomicFlowConfig()
    if getattr(model, "centering", "none") != config.centering:
        raise ValueError("model and flow centering settings differ")
    centered = config.centering == "geometric_per_frame"
    history = history[:, -history_frames:]
    planar = coordinate_dim == 2
    if planar:
        if cell is not None or pbc is not None:
            raise ValueError("planar flow does not use a periodic cell")
        history = _in_plane(history)
    graph = None
    if cuda_graph:
        from ._flow_graph import FlowGraph
        graph = FlowGraph(model, history, mask, history_frames, use_cache, cell, pbc)
    committed = center_coordinates(history, mask) if centered else history
    legacy = config.noise_protocol == "legacy_serial"
    initial = committed[:, 0] if legacy else committed[:, -1]
    if not legacy:
        # Preserve seeded source draws: rollout previously reserved one seed for history noise.
        seed_device = generator.device if generator is not None else history.device
        torch.empty((), device=seed_device, dtype=torch.int64).random_(generator=generator)
    valid = mask[..., None]

    def project(q):
        if planar:
            q = _in_plane(q)
        if centered:
            return center_coordinates(q, mask)
        return torch.where(valid, q, initial)

    encodes = 0

    def field(q, time):
        nonlocal encodes, cache
        if cache is None or not use_cache:
            cache = model.encode_history(committed, atomic_numbers, masses, mask, h, cell, pbc)
            encodes += 1
            if graph is not None:
                cache = graph.bind(cache)
        clocks = q.new_full((len(q),), time)
        if graph is not None and cache.frames == history_frames:
            velocity = graph.replay(q, clocks)
        else:
            velocity = model.predict_cached(q, clocks, cache)
        if planar:
            velocity = _in_plane(velocity)
        if centered:
            return center_coordinates(velocity, mask)
        return torch.where(valid, velocity, 0)

    result = []
    for _ in range(frames):
        if legacy:
            # Old checkpoints drew history and source noise from the same generator.
            _draw_history_noise(committed, generator)
        anchor = committed[:, -1]
        cache = None
        q = project(source(anchor, config, generator, mask=mask, coordinate_dim=coordinate_dim))
        for step in range(steps):
            direction = field(q, step / steps)
            if method == "midpoint":
                midpoint = project(q + direction * (.5 / steps))
                direction = field(midpoint, (step + .5) / steps)
            q = project(q + direction / steps)
        if not torch.isfinite(q).all():
            raise FloatingPointError("nonfinite generated positions")
        result.append(q)
        committed = torch.cat((committed, q[:, None]), dim=1)[:, -history_frames:]
        if on_progress is not None:
            on_progress(1)
    return dict(q=torch.stack(result, dim=1), nfe=frames * steps * (2 if method == "midpoint" else 1),
                history_encodes=encodes, history=committed[:, -1:])


def validate_generation(generation):
    """Validate the single-frame generation recipe."""
    allowed = {'representation', 'history_frames', 'window_frames', 'stride', 'time_unit',
               'max_train_windows', 'max_validation_windows', 'training_lag_range', 'training_lag_sampling',
               'train_samples_per_epoch', 'coordinate_dim'}
    if set(generation)-allowed:
        raise ValueError(f'unknown generation settings: {set(generation)-allowed}')
    for name in ('history_frames', 'stride'):
        if type(generation.get(name)) is not int or generation[name] < 1:
            raise ValueError(f'{name} must be a positive integer')
    if "window_frames" in generation:
        length = generation["window_frames"]
        if type(length) is not int or length < 2:
            raise ValueError("window_frames must be an integer >= 2")
    samples = generation.get('train_samples_per_epoch')
    if samples is not None:
        if type(samples) is not int or samples < 1:
            raise ValueError('train_samples_per_epoch must be a positive integer or null')
        if generation.get('max_train_windows') is not None:
            raise ValueError('train_samples_per_epoch cannot be combined with max_train_windows')
    limits = generation.get('training_lag_range')
    if limits is not None and (not isinstance(limits, (list, tuple)) or len(limits) != 2 or
                               any(type(x) is not int for x in limits) or not 1 <= limits[0] <= limits[1]):
        raise ValueError('training_lag_range must be two ordered positive frame counts')
    sampling = generation.get('training_lag_sampling')
    if sampling is not None and (sampling != 'log_uniform_floor' or limits is None):
        raise ValueError('training_lag_sampling requires training_lag_range and must be log_uniform_floor')
    representation = generation.get('representation')
    if representation == 'geometric_positions':
        if type(generation.get('coordinate_dim')) is not int or generation['coordinate_dim'] not in (2, 3):
            raise ValueError('geometric_positions requires coordinate_dim 2 or 3')
        if generation.get('time_unit') != 'step':
            raise ValueError('geometric_positions measures time in steps')
    elif representation == 'atomic_positions':
        if generation.get('time_unit') not in ('fs', 'ps', 'ns'):
            raise ValueError('declare the physical time unit fs/ps/ns')
        if 'coordinate_dim' in generation:
            raise ValueError('atomic_positions uses the existing three-dimensional recipe')
    else:
        raise ValueError('generation representation must be atomic_positions or geometric_positions')
