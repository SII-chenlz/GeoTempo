"""Epoch training with deterministic validation and resumable moving averages."""

import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import platform
import random
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset

from .configuration import CheckpointRollout, read_config
from .logging import TrainingLog, dataset_description
from . import distributed as distributed


@dataclass
class Settings:
    epochs: int = 1000
    batch_size: int = 512
    learning_rate: float = 1e-4
    seed: int = 0
    device: str = "cpu"
    dtype: str = "float32"
    weight_decay: float = .01
    grad_clip: float = 1.
    ema_decay: float = .999
    scheduler_patience: int | None = 40
    scheduler_factor: float = .8
    min_learning_rate: float = 1e-6
    early_stopping_patience: int | None = None
    early_stopping_min_delta: float = 0.
    validation_fraction: float = 1.
    validation_every_epochs: int = 1
    activation_checkpointing: bool = True
    batch_by_system: bool = False
    checkpoint_metric: str = "ema_val_loss"
    checkpoint_rollout: CheckpointRollout | dict | None = None

    @classmethod
    def from_checkpoint(cls, settings):
        # Checkpoints predating this option trained without activation recomputation.
        return cls(**{"activation_checkpointing": False, **settings})

    def __post_init__(self):
        if self.checkpoint_metric not in ('ema_val_loss', 'rollout_ade'):
            raise ValueError('checkpoint_metric must be ema_val_loss or rollout_ade')
        if isinstance(self.checkpoint_rollout, dict):
            self.checkpoint_rollout = CheckpointRollout(**self.checkpoint_rollout)
        elif self.checkpoint_rollout is not None and not isinstance(self.checkpoint_rollout, CheckpointRollout):
            raise ValueError('checkpoint_rollout must be a mapping')
        if self.checkpoint_metric == 'rollout_ade' and self.checkpoint_rollout is None:
            self.checkpoint_rollout = CheckpointRollout()
        if type(self.activation_checkpointing) is not bool:
            raise ValueError("activation_checkpointing must be a boolean")
        if type(self.batch_by_system) is not bool:
            raise ValueError("batch_by_system must be a boolean")
        for name in ("epochs", "batch_size", "validation_every_epochs"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.validation_fraction) not in (int, float) or not 0 < self.validation_fraction <= 1:
            raise ValueError("validation_fraction must be in (0, 1]")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if self.dtype not in ("float32", "float64"):
            raise ValueError("dtype must be float32 or float64")
        if not 0 < self.ema_decay < 1:
            raise ValueError("ema_decay must be in (0, 1)")
        for name in ("learning_rate", "grad_clip"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        if self.early_stopping_patience is not None and (
                type(self.early_stopping_patience) is not int or self.early_stopping_patience < 1):
            raise ValueError("early_stopping_patience must be a positive integer or null")
        if not math.isfinite(self.early_stopping_min_delta) or self.early_stopping_min_delta < 0:
            raise ValueError("early_stopping_min_delta must be finite and nonnegative")
        if self.scheduler_patience is not None and (
                type(self.scheduler_patience) is not int or self.scheduler_patience < 0):
            raise ValueError("scheduler_patience must be a nonnegative integer or null")
        if not 0 < self.scheduler_factor < 1:
            raise ValueError("scheduler_factor must be between zero and one")
        if not math.isfinite(self.min_learning_rate) or not 0 <= self.min_learning_rate <= self.learning_rate:
            raise ValueError("min_learning_rate must be finite and between zero and learning_rate")


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_name(path.name+".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


@torch.no_grad()
def update_ema(average, model, decay):
    target = average.state_dict()
    for name, value in model.state_dict().items():
        if value.is_floating_point() or value.is_complex():
            target[name].lerp_(value, 1-decay)
        else:
            target[name].copy_(value)


def _loss_result(result):
    if len(result) not in (2, 3):
        raise ValueError('loss adapter must return loss, weight and optional components')
    loss, weight, *parts = result
    return loss, weight, parts[0] if parts else {}


def _add_components(totals, parts, weight):
    if parts.keys() != totals.keys():
        raise ValueError('loss component names differ from adapter.loss_component_names')
    for name, value in parts.items():
        component = value.detach()
        if component.device.type == "mps":
            component = component.cpu()
        totals[name] = totals[name]+component.double()*weight


def _reduce_components(totals, count, device):
    result = {}
    for name, value in totals.items():
        total, weight = distributed.global_totals(float(value), count, device)
        if not math.isfinite(total):
            raise FloatingPointError(f'nonfinite loss component: {name}')
        result[name] = total/max(weight, 1)
    return result


@torch.no_grad()
def evaluate(model, loader, adapter, settings, *, with_components=False):
    model.eval()
    validation_seed = settings.seed + 100003 + 1000003*distributed.rank()
    generator = torch.Generator(device=settings.device).manual_seed(validation_seed)
    total, count = 0., 0
    components = dict.fromkeys(getattr(adapter, 'loss_component_names', ()), 0.)
    for batch in loader:
        loss, weight, parts = _loss_result(adapter.loss(model, batch, generator))
        _add_components(components, parts, weight)
        if distributed.world_size() == 1 and not torch.isfinite(loss):
            raise FloatingPointError("nonfinite validation loss")
        total += float(loss)*weight
        count += weight
    reduced = _reduce_components(components, count, settings.device)
    total, count = distributed.global_totals(total, count, settings.device)
    if not math.isfinite(total):
        raise FloatingPointError("nonfinite validation loss on at least one rank")
    if not count:
        raise ValueError("validation split is empty")
    return (total/count, reduced) if with_components else total/count


def _validation_subset(dataset, count, seed):
    if count == len(dataset):
        return dataset
    # Subset forwards the original indices to the dataset, preserving their lags.
    return Subset(dataset, random.Random(seed).sample(range(len(dataset)), count))


def check_output(output, checkpoint, dry_run=False):
    out = Path(output)
    if out.exists() and not out.is_dir():
        raise FileExistsError("output must be a directory")
    if checkpoint is None and not dry_run and out.exists() and any(out.iterdir()):
        raise FileExistsError("output directory is not empty; use --resume or a new output directory")


def fit(adapter, output, settings, checkpoint=None, *, dry_run=False, _log=None):
    """Adapters own the model, data contracts, objective and inference payload."""
    with distributed.session(settings.device):
        if _log is not None:
            result = _fit(adapter, output, settings, checkpoint, log=_log)
        else:
            distributed.check_output(check_output, output, checkpoint, dry_run)
            if dry_run:
                result = _fit(adapter, output, settings, checkpoint, dry_run=True)
            else:
                with distributed.training_log(output) as log:
                    result = _fit(adapter, output, settings, checkpoint, log=log)
        if distributed.world_size() > 1:
            dist.barrier()
        return result


def _fit(adapter, output, settings, checkpoint=None, *, dry_run=False, log=None):
    out = Path(output)
    world, rank = distributed.world_size(), distributed.rank()
    if settings.batch_size % world or settings.batch_size < world:
        raise ValueError("global batch_size must be divisible by world_size and at least world_size")
    torch.manual_seed(settings.seed)
    if torch.cuda.is_available():
        (torch.cuda.manual_seed if world > 1 else torch.cuda.manual_seed_all)(settings.seed)
    model = adapter.model.to(device=settings.device, dtype=getattr(torch, settings.dtype))
    train_set, val_set = adapter.datasets
    if not len(train_set) or not len(val_set):
        raise ValueError("training and validation splits must be nonempty")
    recipe = adapter.recipe()
    start, global_step, best = 0, 0, math.inf
    stopping_best, bad_epochs = math.inf, 0
    if checkpoint is not None:
        if checkpoint.get('distributed', {}).get('world_size', 1) != world:
            raise ValueError('resume requires the same world_size; changing topology changes RNG and batch semantics')
        if checkpoint["recipe"] != recipe:
            raise ValueError("resume model recipe differs")
        previous = asdict(Settings.from_checkpoint(checkpoint["settings"]))
        for key, value in asdict(settings).items():
            if key != "epochs" and previous[key] != value:
                raise ValueError(f"resume cannot change {key}")
        start, global_step, best = checkpoint["completed_epochs"], checkpoint["global_step"], checkpoint["best"]
        if settings.epochs < start:
            raise ValueError("total epochs precede completed epochs")
        model.load_state_dict(checkpoint["model"])
        stopping = checkpoint.get("early_stopping", dict(best=best, bad_epochs=0))
        stopping_best, bad_epochs = stopping["best"], stopping["bad_epochs"]
    def should_stop():
        return settings.early_stopping_patience is not None and bad_epochs >= settings.early_stopping_patience
    validation_count = max(1, math.floor(len(val_set)*settings.validation_fraction))
    summary = dict(completed_epochs=start, total_epochs=settings.epochs, training_windows=len(train_set),
                   validation_windows=validation_count, parameters=sum(p.numel() for p in model.parameters()),
                   data=adapter.data_path, settings=asdict(settings), recipe=recipe,
                   dataset_counts=adapter.dataset_counts() if hasattr(adapter, 'dataset_counts') else None,
                   runtime=dict(python=platform.python_version(), torch=str(torch.__version__),
                                cuda=torch.version.cuda, device=settings.device, world_size=world,
                                backend=dist.get_backend() if world > 1 else None,
                                global_batch_size=settings.batch_size, per_rank_batch_size=settings.batch_size//world,
                                device_name=torch.cuda.get_device_name(settings.device) if settings.device.startswith("cuda") else settings.device))
    rollout = None
    if settings.checkpoint_metric == 'rollout_ade':
        rollout = adapter.rollout_validation(settings)
        summary['rollout_validation_clips'] = len(rollout)
    if dry_run:
        if rank == 0:
            print(json.dumps(dict(summary, training_started=False), indent=2))
        return model
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=settings.scheduler_factor, patience=settings.scheduler_patience,
        min_lr=settings.min_learning_rate) if settings.scheduler_patience is not None else None)
    loader_rng = torch.Generator().manual_seed(settings.seed+1)
    noise_rng = torch.Generator(device=settings.device).manual_seed(settings.seed+2+1000003*rank)
    # Validation loader never consumes the shuffle or global RNG streams.
    validation_rng = torch.Generator().manual_seed(settings.seed+3)
    if settings.batch_by_system:
        sampler = distributed.SystemBatchSampler(train_set, settings.batch_size, rank, world, settings.seed+1)
        train_loader = DataLoader(distributed.SystemWindows(train_set), batch_sampler=sampler, generator=loader_rng)
    elif world > 1:
        sampler = distributed.GlobalBatchSampler(len(train_set), settings.batch_size, rank, world, settings.seed+1)
        train_loader = DataLoader(distributed.TrainingShard(train_set), batch_sampler=sampler, generator=loader_rng)
    else:
        train_loader = DataLoader(train_set, batch_size=settings.batch_size, shuffle=True, generator=loader_rng)
    if world > 1:
        objective = DistributedDataParallel(distributed.Objective(adapter),
                    device_ids=[torch.cuda.current_device()] if settings.device.startswith('cuda') else None,
                    broadcast_buffers=False)
        torch.manual_seed(settings.seed+1000003*rank)
        if settings.device.startswith('cuda'):
            torch.cuda.manual_seed(settings.seed+1000003*rank)
    # DDP's constructor broadcasts raw parameters; EMA starts from that common state.
    average = deepcopy(model).requires_grad_(False).eval()
    if checkpoint is not None:
        average.load_state_dict(checkpoint["ema_model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler is not None and checkpoint.get("scheduler") is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
        state = checkpoint['distributed']['rank_states'][rank] if world > 1 else checkpoint
        loader_rng.set_state(state["loader_rng"])
        noise_rng.set_state(state["noise_rng"])
        torch.set_rng_state(state["rng"])
        if settings.device.startswith("cuda"):
            if world > 1:
                torch.cuda.set_rng_state(state['cuda_rng'])
            else:
                torch.cuda.set_rng_state_all(state["cuda_rng"])
    if should_stop():
        log.status(f"Already stopped at epoch {start}: EMA validation patience exhausted")
        return model.eval()
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
    log.configuration(summary)
    log.event(f"[CONFIG] optimizer={type(optimizer).__name__} | validation_weights=raw,ema | "
              f"selection_metric={settings.checkpoint_metric} | last_checkpoint_every_epochs=10")
    parallel = f" | world_size={world} | per_rank_batch_size={settings.batch_size//world}" if world > 1 else ''
    log.status(f"{'Resume' if checkpoint is not None else 'Start'}: epoch {start}/{settings.epochs} | "
               f"{dataset_description(summary)} | batch_size={settings.batch_size}{parallel} | log={log.path}")
    for epoch in range(start, settings.epochs):
        epoch_number = epoch+1
        if world > 1 or settings.batch_by_system:
            sampler.set_epoch(epoch)
        started = time.perf_counter()
        epoch_lr = optimizer.param_groups[0]["lr"]
        model.train()
        total, count = 0., 0
        components = dict.fromkeys(getattr(adapter, 'loss_component_names', ()), 0.)
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if world > 1 or settings.batch_by_system:
                batch, active = batch
            if world > 1:
                loss, weight, parts = _loss_result(objective(batch, noise_rng))
                weight = weight if bool(active.all()) else 0
                backward_loss = distributed.weighted_loss(loss, weight)
            else:
                loss, weight, parts = _loss_result(adapter.loss(model, batch, noise_rng))
                backward_loss = loss
            _add_components(components, parts, weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite training loss")
            backward_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            update_ema(average, model, settings.ema_decay)
            global_step += 1
            total += float(loss.detach())*weight
            count += weight
        train_components = _reduce_components(components, count, settings.device)
        total, count = distributed.global_totals(total, count, settings.device)
        validation_record = {}
        score = None
        if epoch_number == 1 or epoch_number % settings.validation_every_epochs == 0:
            subset = _validation_subset(val_set, validation_count, settings.seed+epoch_number)
            if settings.batch_by_system:
                indices = subset.indices if isinstance(subset, Subset) else range(len(val_set))
                val_batches = distributed.SystemBatchSampler(val_set, settings.batch_size, rank, world, settings.seed,
                                                              indices=indices)
                val_loader = DataLoader(distributed.SystemWindows(val_set, validation=True),
                                        batch_sampler=val_batches, generator=validation_rng)
            else:
                val_loader = DataLoader(subset, batch_size=settings.batch_size//world,
                                        sampler=range(rank, len(subset), world), generator=validation_rng)
            validation, validation_components = evaluate(model, val_loader, adapter, settings, with_components=True)
            ema_validation, ema_components = evaluate(average, val_loader, adapter, settings, with_components=True)
            validation_record.update(validation=validation, ema_validation=ema_validation)
            if components:
                validation_record.update(validation_components=validation_components,
                                         ema_validation_components=ema_components)
            if scheduler is not None:
                scheduler.step(ema_validation)
            if rollout is None:
                score = ema_validation
            if ema_validation < stopping_best-settings.early_stopping_min_delta:
                stopping_best, bad_epochs = ema_validation, 0
            else:
                bad_epochs += 1
        if rollout is not None:
            validation_record['checkpoint_metric'] = settings.checkpoint_metric
            if epoch_number % settings.checkpoint_rollout.every_epochs == 0:
                result = rollout.evaluate(average)
                if result is None:
                    validation_record['rollout_validation_failed'] = True
                else:
                    score, fde = result
                    validation_record.update(ema_rollout_ade=score, ema_rollout_fde=fde)
        improved = score is not None and score < best
        if improved:
            best = score
        record = dict(epoch=epoch_number, step=global_step, train_loss=total/count, best=best,
                      learning_rate=epoch_lr, next_learning_rate=optimizer.param_groups[0]["lr"],
                      early_stopping_bad_epochs=bad_epochs, stopped_early=should_stop(), **validation_record)
        if components:
            record['train_components'] = train_components
        rank_states = (distributed.gather_rng(distributed.capture_rng(loader_rng, noise_rng, settings.device))
                       if world > 1 else None)
        state = dict(runtime_version=1, completed_epochs=epoch_number, global_step=global_step,
                     best=best, model=model.state_dict(), ema_model=average.state_dict(),
                     early_stopping=dict(best=stopping_best, bad_epochs=bad_epochs),
                     optimizer=optimizer.state_dict(), settings=asdict(settings), recipe=recipe,
                     scheduler=scheduler.state_dict() if scheduler is not None else None,
                     data_path=adapter.data_path,
                     loader_rng=loader_rng.get_state(), noise_rng=noise_rng.get_state(),
                     rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if settings.device.startswith("cuda") and world == 1 else [],
                     metrics=record)
        if rank_states is not None:
            state['distributed'] = dict(world_size=world, rank_states=rank_states)
        if rank != 0:
            if should_stop():
                break
            continue
        state.update(adapter.inference_payload(settings, global_step))
        saved = []
        if epoch_number % 10 == 0 or epoch_number == settings.epochs or should_stop():
            atomic_save(state, out/"last.pt")
            saved.append('last')
        if improved:
            atomic_save(state, out/"best.pt")
            saved.insert(0, 'best')
        log.epoch(record, settings.epochs, time.perf_counter()-started, saved)
        if should_stop():
            break
    best_label = 'EMA validation' if rollout is None else 'EMA rollout ADE'
    selection = (f"best {best_label}={best:.6g}, checkpoint={out/'best.pt'}" if math.isfinite(best)
                 else f"no finite {best_label} score for checkpoint selection")
    log.status(f"Finished at epoch {epoch+1 if start < settings.epochs else start}; "
               f"{'early stopping; ' if should_stop() else ''}{selection}")
    return model.eval()


def main(build_adapter, argv=None, *, restore_recipe=None):
    parser = argparse.ArgumentParser(description="Epoch training with EMA and resumable checkpoints.")
    parser.add_argument("--config", default="train.yaml")
    parser.add_argument("--resume", nargs="?", const="auto", help="checkpoint path; default: configured output/last.pt")
    parser.add_argument("--dry-run", action="store_true", help="validate without optimizer updates")
    args = parser.parse_args(argv)
    config = read_config(args.config)
    checkpoint = None
    if args.resume:
        if args.resume == "auto" and "output" not in config:
            parser.error("--resume without a path requires output in config")
        path = Path(config["output"])/"last.pt" if args.resume == "auto" else Path(args.resume).expanduser()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("runtime_version") != 1:
            parser.error("unsupported checkpoint format")
        if restore_recipe is not None:
            checkpoint["recipe"] = restore_recipe(checkpoint["recipe"])
        build_adapter = getattr(build_adapter, "from_checkpoint", build_adapter)
        output = str(path.resolve().parent)
        if "output" in config and Path(config["output"]).resolve() != path.resolve().parent:
            parser.error("configured output must be the checkpoint directory")
    else:
        output = config.get("output")
        if not output:
            parser.error("config requires output")
    data = config.get("data") or (checkpoint["data_path"] if checkpoint else None)
    if not data:
        parser.error("config requires data")
    defaults = (Settings.from_checkpoint(checkpoint["settings"]) if checkpoint
                else Settings(device="cuda" if torch.cuda.is_available() else "cpu"))
    options = asdict(defaults)
    options.update(config.get("training", {}))
    settings = Settings(**options)
    recipe = deepcopy(checkpoint["recipe"]) if checkpoint else {}
    for section in ("network", "flow", "generation"):
        if section in config:
            recipe.setdefault(section, {}).update(config[section])
    torch.set_num_threads(1)
    torch.manual_seed(settings.seed)
    with distributed.session(settings.device):
        if args.dry_run:
            adapter = build_adapter(data, settings, recipe or None)
            fit(adapter, output, settings, checkpoint, dry_run=True)
        else:
            distributed.check_output(check_output, output, checkpoint)
            with distributed.training_log(output) as log:
                log.status(f"Loading data and constructing model; log={log.path}")
                adapter = build_adapter(data, settings, recipe or None)
                fit(adapter, output, settings, checkpoint, _log=log)
