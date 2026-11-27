"""Load coordinate model weights for inference."""

import torch
from .atomic import AtomicConfig, AtomicCausalFlow
from .atomic_flow import AtomicFlowConfig, validate_generation


def restore_recipe(recipe):
    """Recover the source and history perturbations used when the weights were trained."""
    if "noise_protocol" in recipe["flow"]:
        return recipe
    return {**recipe, "flow": {**recipe["flow"], "noise_protocol": "legacy_serial"}}


def load_model(path, device="cpu", dtype=None, weights="auto"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("runtime_version") != 1:
        raise ValueError("unsupported checkpoint format")
    recipe = restore_recipe(state["recipe"])
    if weights not in ("auto", "raw", "ema"):
        raise ValueError("weights must be auto, raw or ema")
    selected = "ema_model" if weights == "ema" or (weights == "auto" and state.get("ema_model") is not None) else "model"
    if state.get(selected) is None:
        raise ValueError("checkpoint does not contain requested weights")
    dtype = dtype or next(value.dtype for value in state[selected].values() if value.is_floating_point())
    validate_generation(recipe['generation'])
    if recipe['network'].get('edge_coupling') != 'independent_orthogonal':
        raise ValueError('checkpoint must declare independent_orthogonal edge coupling')
    network = AtomicConfig(**recipe["network"])
    flow = AtomicFlowConfig(**recipe['flow'])
    model = AtomicCausalFlow(network, centering=flow.centering)
    model = model.to(device=device, dtype=dtype)
    model.load_state_dict(state[selected])
    return model.eval(), flow, recipe["generation"]

