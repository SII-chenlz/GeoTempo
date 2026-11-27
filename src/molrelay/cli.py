"""Command-line data preparation and configuration checks."""

import argparse
import json
from pathlib import Path

import torch

from .configuration import read_config
from .configuration import validate_causal_config
from .atomic import AtomicCausalFlow
from .atomic_data import AtomicTrajectories, prepare_atomic
from .atomic_flow import predict_window_prefixes, prefix_flow_loss


def main(argv=None):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-config")
    check.add_argument("--config", default="train.yaml")
    demo = commands.add_parser("network-demo")
    demo.add_argument("--config", default="train.yaml")
    inspect = commands.add_parser("inspect-data")
    inspect.add_argument("--data", required=True)
    prepare = commands.add_parser("prepare-atomic")
    prepare.add_argument("--input", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--time-unit", choices=("fs", "ps", "ns"), default="ps")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.command == "prepare-atomic":
        data = prepare_atomic(args.input, args.output, args.time_unit).values
        print(json.dumps(dict(output=str(Path(args.output).resolve()), shape=list(data["q"].shape), units=data["metadata"]["units"])))
        return
    if args.command == "inspect-data":
        payload = torch.load(args.data, map_location="cpu", weights_only=True)
        data = AtomicTrajectories(payload).values
        print(json.dumps(dict(shape=list(data["q"].shape), units=data["metadata"]["units"],
                              representation="atomic_positions", splits=data["splits"].unique().tolist()), indent=2))
        return
    config = read_config(args.config)
    from .experiment import default_recipe, training_window_frames
    defaults = default_recipe(generation=config.get("generation"))
    for section in ("network", "flow", "generation"):
        config[section] = {**defaults[section], **config.get(section, {})}
    network, flow = validate_causal_config(config)
    if args.command == "check-config":
        print(json.dumps(dict(status="valid", representation="atomic_positions", data=config.get("data"),
                              data_exists=Path(config["data"]["path"] if isinstance(config["data"], dict)
                                                    else config["data"]).exists(), training_started=False), indent=2))
        return
    torch.manual_seed(0)
    model = AtomicCausalFlow(network, centering=flow.centering).double().eval()
    gen = config["generation"]
    history_frames = gen["history_frames"]
    anchor = torch.tensor([[[0., 0, 0], [.96, 0, 0], [-.24, .93, 0]]], dtype=torch.float64)
    q = anchor[:, None]+torch.randn(1, training_window_frames(gen), 3, 3, dtype=torch.float64)*.05
    batch = dict(q=q, atomic_numbers=torch.tensor([[8, 1, 1]]), masses=torch.tensor([[16., 1, 1]], dtype=q.dtype),
                 mask=torch.ones(1, 3, dtype=torch.bool), h=torch.ones(1, dtype=q.dtype)*.01)
    loss, weight, _ = prefix_flow_loss(model, batch, history_frames, flow, torch.Generator().manual_seed(0))
    loss.backward()
    if not torch.isfinite(loss) or any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise FloatingPointError("nonfinite atomic demonstration loss or gradients")
    with torch.no_grad():
        clocks = torch.rand(1, q.shape[1] - 1, dtype=q.dtype)
        output = {"dq_ds": predict_window_prefixes(model, batch, q[:, :-1], q[:, 1:], clocks, history_frames)}
    print(json.dumps(dict(parameters=model.parameter_counts(), output={key: list(value.shape) for key, value in output.items()},
                          supervised_coordinates=weight, synthetic_loss=float(loss.detach()), backward_finite=True,
                          optimizer_steps=0, training_started=False), indent=2))
    return
