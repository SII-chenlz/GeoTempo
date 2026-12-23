"""Separate configuration contracts for fitting and sampling."""

from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass(frozen=True)
class CheckpointRollout:
    observed_frames: int | None = None
    frames: int = 10
    every_epochs: int = 10
    steps: int = 20
    method: str = 'midpoint'
    num_samples: int = 1

    def __post_init__(self):
        for name in ('observed_frames', 'frames', 'every_epochs', 'steps', 'num_samples'):
            value = getattr(self, name)
            if name == 'observed_frames' and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f'checkpoint_rollout.{name} must be a positive integer')
        if self.method not in ('euler', 'midpoint'):
            raise ValueError('checkpoint_rollout.method must be euler or midpoint')


def data_source(value, base=None, *, inference=False):
    """Resolve an explicit source description without inferring dataset identity."""
    base = Path(base or Path.cwd())
    def resolve(path):
        if not isinstance(path, str) or not path.strip():
            raise ValueError("data paths must be nonempty strings")
        return str((base/Path(path).expanduser()).resolve())
    if isinstance(value, str):
        return resolve(value)
    allowed = {"format", "path", "files", "topology", "frame_interval", "center", "metadata"}
    if not isinstance(value, dict) or set(value)-allowed or "format" not in value or "path" not in value:
        raise ValueError("data requires format, path and supported source options")
    result = dict(value, path=resolve(value["path"]))
    if result["format"] not in ("tensor", "xtc", "npz_trajectories", "geometric_npz"):
        raise ValueError("unsupported data format")
    if result["format"] == "tensor":
        if set(result)-({"format", "path", "frame_interval"} if inference else {"format", "path"}):
            raise ValueError("tensor data stores its own splits and metadata")
        if "frame_interval" in result:
            import math
            interval = result['frame_interval']
            if isinstance(interval, bool) or not isinstance(interval, (int, float)) or not math.isfinite(interval) or interval <= 0:
                raise ValueError('frame_interval must be positive in the declared time unit')
        return result
    if result["format"] == "geometric_npz" and set(result)-{"format", "path", "files"}:
        raise ValueError("geometric_npz supports path and files; frame_interval belongs in the NPZ")
    if result["format"] != "npz_trajectories" and "metadata" in result:
        raise ValueError("data.metadata is supported only for npz_trajectories")
    if result["format"] == "npz_trajectories":
        if set(result)-{"format", "path", "files", "metadata", "frame_interval"}:
            raise ValueError("npz_trajectories supports path, files, metadata and optional frame_interval")
        if not isinstance(result.get("metadata"), dict):
            raise ValueError("npz_trajectories requires coordinate metadata with units")
        interval = result.get("frame_interval")
        import math
        if interval is not None and (isinstance(interval, bool) or not isinstance(interval, (int, float))
                                     or not math.isfinite(interval) or interval <= 0):
            raise ValueError("frame_interval must be positive in the declared time unit")
    files = result.get("files")
    if inference and isinstance(files, list):
        files = {"observed": files}
    elif inference and isinstance(files, dict) and set(files) == {"test"}:
        pass
    elif not isinstance(files, dict) or set(files) != {"train", "validation", "test"}:
        raise ValueError("data.files requires train, validation and test lists")
    resolved, seen = {}, set()
    for split, paths in files.items():
        if not isinstance(paths, list) or not paths:
            raise ValueError("each data split requires a nonempty file list")
        resolved[split] = []
        for path in paths:
            if not isinstance(path, str) or not path.strip():
                raise ValueError("data files must be nonempty paths")
            full = str((Path(result["path"])/Path(path).expanduser()).resolve())
            if full in seen:
                raise ValueError("a data file cannot be repeated within or across splits")
            seen.add(full)
            resolved[split].append(full)
    result["files"] = resolved["observed"] if "observed" in resolved else resolved
    if result["format"] == "xtc":
        topology = result.get("topology")
        if not isinstance(topology, str) or not topology.strip():
            raise ValueError("xtc data requires a topology path")
        result["topology"] = str((Path(result["path"])/Path(topology).expanduser()).resolve())
        import math
        interval = result.get("frame_interval")
        if interval is not None and (isinstance(interval, bool) or not isinstance(interval, (int, float))
                                     or not math.isfinite(interval) or interval <= 0):
            raise ValueError("frame_interval must be positive ps or null")
        if type(result.get("center", True)) is not bool:
            raise ValueError("center must be boolean")
    return result


def read_document(path, allowed, path_keys, *, inference=False):
    path = Path(path).expanduser().resolve()
    values = yaml.safe_load(path.read_text())
    if not isinstance(values, dict) or any(not isinstance(key, str) for key in values):
        raise ValueError("configuration must be a mapping with string keys")
    unknown = set(values)-set(allowed)
    if unknown:
        raise ValueError(f"unknown configuration sections: {unknown}")
    for key in path_keys:
        if key in values:
            if key == "data" and isinstance(values[key], dict):
                values[key] = data_source(values[key], path.parent, inference=inference)
                continue
            if not isinstance(values[key], str) or not values[key].strip():
                raise ValueError(f"{key} must be a nonempty path")
            value = Path(values[key]).expanduser()
            values[key] = str((path.parent/value).resolve())
    return values


def read_config(path):
    values = read_document(path, {"data", "output", "network", "flow", "generation", "training"}, ("data", "output"))
    for key in ("training", "network", "flow", "generation"):
        if key in values and not isinstance(values[key], dict):
            raise ValueError(f"{key} must be a mapping")
    if set(values.get("generation", {})) & {"steps", "method", "rollout_frames"}:
        raise ValueError("sampling controls belong in the inference configuration")
    return values


def read_sample_config(path):
    input_key = 'data'
    values = read_document(path, {"checkpoint", input_key, "output", "sampling"}, ("checkpoint", input_key, "output"), inference=True)
    for key in ("checkpoint", input_key, "output"):
        if key not in values:
            raise ValueError(f"sampling configuration requires {key}")
    settings = dict(frames=100, steps=20, method='midpoint', device="cpu", seed=2026, weights="auto", cache=True,
                    batch_size=32, num_samples=1, start_frame=0, observed_frames=1,
                    trajectory=0, stride=None, split=None, cuda_graph=False)
    supplied = values.pop("sampling", {})
    if not isinstance(supplied, dict):
        raise ValueError("sampling must be a mapping")
    unknown = set(supplied)-set(settings)
    if unknown:
        raise ValueError(f"unknown sampling settings: {unknown}")
    settings.update(supplied)
    if settings['split'] not in (None, 'test'):
        raise ValueError('split must be test for evaluation or null for extrapolation')
    for key in ("frames", "steps", "seed", "start_frame", "observed_frames", "trajectory", "batch_size", "num_samples"):
        minimum = 0 if key in ("seed", "start_frame", "trajectory") else 1
        if type(settings[key]) is not int or settings[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if settings['stride'] is not None and (type(settings['stride']) is not int or settings['stride'] < 1):
        raise ValueError('stride must be a positive integer or null')
    if settings["method"] not in ('euler', 'midpoint'):
        raise ValueError('method must be euler or midpoint')
    if settings["weights"] not in ("auto", "raw", "ema"):
        raise ValueError("weights must be auto, raw or ema")
    if not isinstance(settings["device"], str) or not settings["device"].strip():
        raise ValueError("device must be a nonempty string")
    if type(settings["cache"]) is not bool:
        raise ValueError("cache must be a boolean")
    if type(settings["cuda_graph"]) is not bool:
        raise ValueError("cuda_graph must be a boolean")
    if settings["cuda_graph"] and not settings["cache"]:
        raise ValueError("cuda_graph requires cache")
    settings["no_cache"] = not settings.pop("cache")
    return dict(values, **settings)
