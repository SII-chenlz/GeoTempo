"""Atomic coordinate adaptation for epoch training."""

from dataclasses import asdict
import torch

from .atomic import AtomicConfig, AtomicCausalFlow, CLOCK_FEATURES
from .atomic_flow import AtomicFlowConfig, prefix_flow_loss, validate_generation
from .atomic_data import AtomicTrajectories, RollingAtomicWindows
from ._training.rollout_validation import RolloutValidation


def _network_recipe(config):
    network = asdict(config)
    if not config.local_attention:
        # Preserve the legacy recipe, including the strict resume comparison.
        del network["local_attention"]
    return network


def default_recipe(time_unit="ps", *, generation=None):
    gen = dict(representation="atomic_positions", history_frames=8, stride=1, time_unit=time_unit)
    gen.update(generation or {})
    history = gen["history_frames"]
    if type(history) is not int or history < 1:
        raise ValueError("history_frames must be a positive integer")
    gen.setdefault("window_frames", history + 1)
    return dict(network=_network_recipe(AtomicConfig()), flow=asdict(AtomicFlowConfig()), generation=gen)


def training_window_frames(generation):
    return generation.get("window_frames", generation["history_frames"] + 1)


class Experiment:
    @classmethod
    def from_checkpoint(cls, data_path, settings, recipe):
        return cls(data_path, settings, recipe, from_checkpoint=True)

    def __init__(self, data_path, settings, recipe=None, *, from_checkpoint=False):
        self.data_path, self.settings = data_path, settings
        self.data = AtomicTrajectories.load(data_path)
        if settings.batch_by_system:
            self.data.validate_system_batches()
        generation = (recipe or {}).get("generation", {})
        defaults = default_recipe(self.data.values["metadata"]["units"]["time"], generation=generation)
        metadata = self.data.values["metadata"]
        geometric = metadata["representation"] == "geometric_positions"
        if geometric:
            defaults["generation"].update(
                representation="geometric_positions", coordinate_dim=metadata["coordinate_dim"])
            for key in ("representation", "coordinate_dim"):
                if key in generation and generation[key] != defaults["generation"][key]:
                    raise ValueError(f"data and generation {key} differ")
        elif defaults["generation"]["representation"] == "geometric_positions":
            raise ValueError("geometric generation requires geometric data")
        if from_checkpoint and "window_frames" not in generation:
            # Missing in older checkpoints; preserve their sampling rule and serialized recipe.
            del defaults["generation"]["window_frames"]
        for section, values in (recipe or {}).items():
            if section not in defaults:
                raise ValueError(f"unsupported configuration section: {section}")
            if section != "generation":
                defaults[section].update(values)
        recipe = defaults
        self.network, self.flow = AtomicConfig(**recipe["network"]), AtomicFlowConfig(**recipe["flow"])
        self.generation = dict(recipe["generation"])
        if self.generation.get('training_lag_range') is not None:
            self.generation.setdefault('training_lag_sampling', 'log_uniform_floor')
        validate_generation(self.generation)
        if geometric and (self.flow.centering != "none" or self.flow.noise_protocol != "completed_frame"):
            raise ValueError("geometric sequences require centering=none and completed_frame noise")
        if self.generation.get('train_samples_per_epoch') is None:
            self.generation.pop('train_samples_per_epoch', None)
        if self.data.values["metadata"]["units"]["time"] != self.generation["time_unit"]:
            raise ValueError("physical time units differ")
        self.model = AtomicCausalFlow(
            self.network, centering=self.flow.centering,
            activation_checkpointing=settings.activation_checkpointing,
        )
        gen = self.generation
        self.datasets = tuple(RollingAtomicWindows(self.data, training_window_frames(gen), gen["stride"], split,
                                           max_windows=gen.get(key), seed=settings.seed, lag_range=gen.get("training_lag_range"),
                                           samples_per_epoch=gen.get('train_samples_per_epoch') if split == 0 else None)
                              for split, key in ((0, "max_train_windows"), (1, "max_validation_windows")))
        self.loss_component_names = ()
        if self.flow.local_distance_weight:
            self.loss_component_names = ('fm_loss', 'local_distance_loss', 'weighted_local_distance_loss', 'total_loss')

    def recipe(self):
        return dict(network=_network_recipe(self.network), flow=asdict(self.flow), generation=self.generation)

    def dataset_counts(self):
        splits = self.data.values['splits']
        return {name: int((splits == index).sum())
                for index, name in enumerate(('train', 'val', 'test'))}

    def rollout_validation(self, settings):
        return RolloutValidation(self.data.values, self.generation, self.flow, settings)

    def loss(self, model, batch, generator):
        dtype = getattr(torch, self.settings.dtype)
        batch = {key: value.to(device=self.settings.device, dtype=dtype if value.is_floating_point() else value.dtype)
                 for key, value in batch.items()}
        loss, weight, parts = prefix_flow_loss(model, batch, self.generation["history_frames"], self.flow, generator,
                                              coordinate_dim=self.generation.get("coordinate_dim"))
        if self.loss_component_names:
            selected = loss if model.training else parts['fm_loss']
            return selected, weight, {name: parts[name] for name in self.loss_component_names}
        return loss, weight

    def inference_payload(self, settings, step):
        values = self.data.values
        times = values['times'][values['splits'] == 0]
        return dict(frame_intervals=torch.unique(times[:, 1]-times[:, 0]).tolist(),
                    clock_features=list(CLOCK_FEATURES))

