"""Directly trainable exponential-distance radial expansion."""

import unittest

import torch

from molrelay.features import PairInteraction


class RadialTests(unittest.TestCase):
    def test_zero_coefficient_is_constant_with_direct_coefficient_gradient(self):
        radial = PairInteraction(8, 4, 5.).double().radial
        distances = torch.tensor([0., .7, 2., 5.], dtype=torch.float64)
        with torch.no_grad():
            radial.beta.zero_()
        result = radial(distances)
        torch.testing.assert_close(result, torch.ones(4, 4, dtype=distances.dtype), rtol=0, atol=0)
        result.sum().backward()
        expected = -(distances.neg().exp()[:, None]-radial.mu.detach()).square().sum(0)
        torch.testing.assert_close(radial.beta.grad, expected, rtol=1e-14, atol=1e-14)


if __name__ == '__main__':
    unittest.main()
