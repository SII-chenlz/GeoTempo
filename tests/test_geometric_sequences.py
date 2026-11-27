"""Generic coordinate input, rollout, and planar dynamics acceptance tests."""

import numpy as np
import pytest
import torch
import yaml

from molrelay._training.engine import main as train
from molrelay.atomic import AtomicCausalFlow, AtomicConfig
from molrelay.atomic_flow import AtomicFlowConfig, atomic_rollout, prefix_flow_loss
from molrelay.checkpoint import restore_recipe
from molrelay.experiment import Experiment
from molrelay.inference import generate


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("dim", [2, 3])
def test_coordinate_only_training_resume_and_generation(tmp_path, dim):
    q = np.arange(5, dtype=np.float32)[:, None, None] * np.ones((1, 1, dim), dtype=np.float32)
    for name in ("train", "validation", "test"):
        np.savez(tmp_path / f"{name}.npz", q=q)
    data = dict(format="geometric_npz", path=".", files={
        name: [f"{name}.npz"] for name in ("train", "validation", "test")})
    config = dict(data=data, output="run",
                  network=dict(width=8, heads=1, condition_layers=1, flow_layers=1, radial_basis=4),
                  generation=dict(history_frames=2),
                  flow=dict(reference_scale=0.2, history_translation_noise=0.1),
                  training=dict(epochs=1, batch_size=2, validation_fraction=1.0, device="cpu"))
    training = tmp_path / "train.yaml"
    training.write_text(yaml.safe_dump(config))
    train(Experiment, ["--config", str(training)], restore_recipe=restore_recipe)
    config["training"]["epochs"] = 2
    training.write_text(yaml.safe_dump(config))
    train(Experiment, ["--config", str(training), "--resume"], restore_recipe=restore_recipe)
    checkpoint = tmp_path / "run" / "last.pt"
    saved = torch.load(checkpoint, weights_only=True)
    assert saved["completed_epochs"] == 2
    assert saved["recipe"]["generation"]["coordinate_dim"] == dim

    inference = tmp_path / "infer.yaml"
    inference.write_text(yaml.safe_dump(dict(checkpoint=str(checkpoint), data=data, output="forecast.npz",
        sampling=dict(split="test", observed_frames=2, frames=3, num_samples=2, steps=2))))
    with np.load(generate(inference), allow_pickle=False) as forecast:
        assert forecast["q"].shape == (1, 2, 3, 1, dim)
        np.testing.assert_array_equal(forecast["mask"], [[True]])
        np.testing.assert_array_equal(forecast["frame_index"], [2, 3, 4])
        np.testing.assert_array_equal(forecast["observed_frame_index"], [0, 1])
        assert np.isfinite(forecast["q"]).all()
    assert not (tmp_path / "metrics.json").exists()


def make_batch(q, mask=None):
    b, _, n, _ = q.shape
    mask = torch.ones(b, n, dtype=torch.bool) if mask is None else mask
    return dict(q=q, mask=mask, atomic_numbers=mask.long(), masses=q.new_ones(b, n), h=q.new_ones(b))


@pytest.mark.parametrize("method", ["euler", "midpoint"])
def test_planar_flow_projects_noise_and_every_integration_evaluation(method, monkeypatch):
    torch.manual_seed(2)
    batch = make_batch(torch.nn.functional.pad(torch.randn(2, 4, 1, 2), (0, 1)))
    model = AtomicCausalFlow(AtomicConfig(width=8, heads=1, condition_layers=1, flow_layers=1, radial_basis=4))
    original_encode = model.encode_history
    original_prefix = model.predict_prefixes_cached
    original_field = model.predict_cached

    def observe(call):
        def check(q, *args, **kwargs):
            assert not q[..., 2].any()
            return call(q, *args, **kwargs)
        return check

    def with_normal_velocity(q, *args, **kwargs):
        field = original_field(q, *args, **kwargs)
        field[..., 2] = 10
        return field

    monkeypatch.setattr(model, "encode_history", observe(original_encode))
    monkeypatch.setattr(model, "predict_prefixes_cached", observe(original_prefix))
    monkeypatch.setattr(model, "predict_cached", observe(with_normal_velocity))
    flow = AtomicFlowConfig(history_clean_probability=0)
    loss, weight, _ = prefix_flow_loss(model, batch, 3, flow, coordinate_dim=2)
    loss.backward()
    assert weight == 2 * 3 * 2
    assert torch.isfinite(loss)
    model.eval()
    result = atomic_rollout(model, batch["q"], batch["atomic_numbers"], batch["masses"],
                            batch["mask"], batch["h"], 3, config=flow, steps=3,
                            method=method, coordinate_dim=2)
    assert not result["q"][..., 2].any()


def test_node_mask_types_and_intervals_are_shared_by_fitting_and_generation(tmp_path):
    from molrelay.atomic_data import AtomicTrajectories
    from molrelay.inference_data import Observations

    short = tmp_path / "short.npz"
    long = tmp_path / "long.npz"
    np.savez(short, q=np.ones((2, 2, 2)), frame_interval=0.4)
    q = np.ones((1, 3, 3, 2))
    q[:, :, 1] = np.nan
    np.savez(long, q=q, mask=[[True, False, True]], node_types=[0, -1, 5])
    source = dict(format="geometric_npz", path=str(tmp_path),
                  files=dict(train=[str(short)], validation=[str(long)], test=[str(long)]))
    with pytest.raises(ValueError, match="cannot be repeated"):
        AtomicTrajectories.load(source)
    test = tmp_path / "test.npz"
    np.savez(test, q=np.ones((1, 1, 2)))
    source["files"]["test"] = [str(test)]
    with pytest.raises(ValueError, match="frame_lengths"):
        AtomicTrajectories.load(source)
    np.savez(test, q=np.ones((2, 1, 2)))
    data = AtomicTrajectories.load(source).values
    assert data["q"].shape == (3, 3, 3, 3)
    torch.testing.assert_close(data["times"][0], torch.tensor([0., 0.4, 0.8], dtype=torch.float64))
    assert data["atomic_numbers"][1].tolist() == [1, 0, 6]
    assert data["mask"].tolist() == [[True, True, False], [True, False, True], [True, False, False]]
    assert not data["q"][..., 2].any()

    np.savez(test, q=np.ones((1, 1, 2)))
    observed = dict(source, files=[str(test)])
    generation = dict(representation="geometric_positions", coordinate_dim=2, time_unit="step", stride=1)
    first = Observations(observed, generation, 0)[0]
    assert first["h"] == 1
    assert first["q"].tolist() == [[[1., 1., 0.]]]
    with pytest.raises(ValueError, match="dimensions differ"):
        Observations(observed, dict(generation, coordinate_dim=3), 0)


@pytest.mark.parametrize("dim", [2, 3])
def test_padded_nodes_leave_seeded_loss_and_rollout_invariant(dim):
    torch.manual_seed(13)
    q = torch.randn(2, 4, 2, dim, dtype=torch.float64)
    if dim == 2:
        q = torch.nn.functional.pad(q, (0, 1))
    original = make_batch(q)
    padded = make_batch(torch.cat((q[..., :1, :], q.new_full((2, 4, 1, 3), 9e4), q[..., 1:, :]), dim=-2),
                        torch.tensor([[True, False, True]]).expand(2, 3))
    model = AtomicCausalFlow(AtomicConfig(width=8, heads=1, condition_layers=1, flow_layers=1, radial_basis=4)).double()
    results = []
    for batch in (original, padded):
        loss, weight, _ = prefix_flow_loss(model, batch, 3, generator=torch.Generator().manual_seed(7),
                                           coordinate_dim=dim)
        results.append((loss, weight))
    torch.testing.assert_close(results[0][0], results[1][0], atol=1e-12, rtol=1e-10)
    assert results[0][1] == results[1][1]
    model.eval()
    predictions = []
    for batch in (original, padded):
        rollout = atomic_rollout(model, batch["q"], batch["atomic_numbers"], batch["masses"], batch["mask"],
                                 batch["h"], 3, generator=torch.Generator().manual_seed(8),
                                 coordinate_dim=dim, steps=2)
        predictions.append(rollout["q"])
    torch.testing.assert_close(predictions[0], predictions[1][..., [0, 2], :], atol=1e-12, rtol=1e-10)


def test_single_node_learns_opposite_planar_directions():
    torch.manual_seed(102)
    model = AtomicCausalFlow(AtomicConfig(width=16, heads=2, condition_layers=1, flow_layers=1, radial_basis=4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    flow = AtomicFlowConfig(reference_scale=0.08, history_translation_noise=0)
    rng = torch.Generator().manual_seed(33)
    clock = torch.arange(4.) - 2
    direction = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]]).repeat(2, 1)
    for _ in range(240):
        velocity = direction * (0.25 + 0.15 * torch.rand(8, 1, generator=rng))
        q = torch.nn.functional.pad(clock[None, :, None] * velocity[:, None], (0, 1)).unsqueeze(2)
        loss, _, _ = prefix_flow_loss(model, make_batch(q), 3, flow, rng, coordinate_dim=2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    velocity = torch.tensor([[.23, .19], [-.23, -.19], [-.19, .23], [.19, -.23]])
    q = torch.nn.functional.pad(clock[None, :, None] * velocity[:, None], (0, 1)).unsqueeze(2)
    batch = make_batch(q)
    model.eval()
    result = atomic_rollout(model, q[:, :3], batch["atomic_numbers"], batch["masses"], batch["mask"], batch["h"],
                            2, config=flow, steps=12, history_frames=3,
                            generator=torch.Generator().manual_seed(99), coordinate_dim=2)["q"]
    target = torch.arange(1, 3)[None, :, None] * velocity[:, None]
    xy = result[:, :, 0, :2]
    assert ((xy * velocity[:, None]).sum(-1) > 0).all()
    assert (xy - target).norm(dim=-1).mean() < 0.75 * target.norm(dim=-1).mean()
