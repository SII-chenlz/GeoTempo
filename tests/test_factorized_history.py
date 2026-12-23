import math
from dataclasses import replace

import pytest
import torch

from molrelay.atomic import AtomicCausalFlow, AtomicConfig
from molrelay.experiment import _network_recipe, default_recipe


def test_spatially_mixed_values_follow_the_same_atom_through_time():
    from molrelay._factorized_history import FactorizedHistoryAttention

    # Unequal logits distinguish the two normalizations from joint attention.
    query = torch.ones((1, 1, 6, 1), dtype=torch.float64)
    key = query.new_tensor([0., math.log(3), 100., 0., math.log(9), 100.]).reshape_as(query)
    scalar = query.new_tensor([0., 2., 1000., 4., 8., 1000.]).reshape_as(query)
    vector = torch.cat((scalar, 2 * scalar, -scalar), dim=-1)
    valid = torch.tensor([[[True, True, False], [True, True, False]]])
    visible = torch.ones(2, 2, dtype=torch.bool).tril()
    attend = FactorizedHistoryAttention(valid, visible)

    scalar_out, vector_out = attend(query, key, scalar, vector)

    # The frame averages are 1.5 and 7.6. At frame 2, atom A weights
    # them equally and atom B uses temporal weights 1/4 and 3/4.
    expected = query.new_tensor([1.5, 1.5, 0., 4.55, 6.075, 0.]).reshape_as(query)
    torch.testing.assert_close(scalar_out, expected)
    torch.testing.assert_close(vector_out, torch.cat((expected, 2 * expected, -expected), dim=-1))


@pytest.mark.parametrize("local_attention", [False, True])
def test_factorized_prefix_fields_match_separate_history_solves(local_attention):
    torch.manual_seed(7)
    config = AtomicConfig(width=8, heads=2, condition_layers=2, flow_layers=2,
                          radial_basis=4, flow_history_query="same_atom",
                          local_attention=local_attention)
    reference = AtomicCausalFlow(config).double().eval()
    factorized = AtomicCausalFlow(replace(config, flow_history_query="factorized")).double().eval()
    factorized.load_state_dict(reference.state_dict())
    clean = torch.randn(2, 3, 3, 3, dtype=torch.float64) * .2
    noisy = clean + .03
    atoms = torch.tensor([[8, 6, 1], [8, 0, 1]])
    mask = atoms != 0
    molecule = (atoms, atoms.double(), mask, clean.new_ones(2))
    clocks = clean.new_tensor([[.1, .3, .7], [.2, .4, .8]])

    full = factorized.encode_history(clean, *molecule)
    joint = reference.encode_history(clean, *molecule)
    assert not torch.allclose(full.kv[0][0], joint.kv[0][0])
    fields = factorized.predict_prefixes_cached(noisy, clocks, full)
    expected_reader = reference.predict_prefixes_cached(noisy, clocks, full)
    torch.testing.assert_close(fields, expected_reader, atol=1e-9, rtol=1e-9)
    for time in range(clean.shape[1]):
        prefix = factorized.encode_history(clean[:, :time + 1], *molecule)
        separate = factorized.predict_cached(noisy[:, time], clocks[:, time], prefix)
        torch.testing.assert_close(fields[:, time], separate, atol=1e-9, rtol=1e-9)

    rotation, _ = torch.linalg.qr(torch.randn(3, 3, dtype=clean.dtype))
    rotated = factorized.encode_history(clean @ rotation, *molecule)
    rotated_fields = factorized.predict_prefixes_cached(noisy @ rotation, clocks, rotated)
    torch.testing.assert_close(rotated_fields, fields @ rotation, atol=1e-9, rtol=1e-9)


def test_factorized_mode_uses_the_existing_recipe_key():
    config = AtomicConfig(flow_history_query="factorized")
    assert _network_recipe(config) == {**default_recipe()["network"], "flow_history_query": "factorized"}
