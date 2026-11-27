"""Validate the atomic geometry and generation contract."""
from ._training.engine import read_config
from .atomic import AtomicConfig
from .atomic_flow import AtomicFlowConfig, validate_generation


def validate_causal_config(config):
    allowed = {"data", "output", "network", "flow", "generation", "training"}
    if set(config)-allowed:
        raise ValueError(f"unknown configuration sections: {set(config)-allowed}")
    generation = config.get("generation", {})
    validate_generation(generation)
    network = AtomicConfig(**config.get("network", {}))
    flow = AtomicFlowConfig(**config.get("flow", {}))
    return network, flow
