from fractions import Fraction as F
from itertools import product
from math import prod

import numpy as np
import pytest

from src.stochastic_tree import (
    binary_nonzero_fixed_point, distribution_moments, distribution_step,
    independent_bell_tree, moment_step, purification_fraction,
)


@pytest.mark.parametrize("values", [
    (F(0),), (F(1), F(1)), (F(1, 2), F(4, 5)),
    (F(1, 3), F(2, 3), F(4, 5)), (F(0), F(1, 2), F(1), F(2, 5)),
])
def test_purification_against_exhaustive_classical_bell_errors(values):
    success, signed = F(0), F(0)
    for bits in product((0, 1), repeat=len(values)):
        weight = prod(((1 + x) / 2 if bit == 0 else (1 - x) / 2
                       for x, bit in zip(values, bits)), start=F(1))
        if len(set(bits)) == 1:
            success += weight
            signed += weight * (1 if bits[0] == 0 else -1)
    p, c = purification_fraction(values)
    assert p == success
    assert p * c == signed


@pytest.mark.parametrize("b", [1, 2, 3, 4])
def test_exact_moments_against_full_distribution_with_zero_and_absence(b):
    distribution = {None: F(1, 5), F(0): F(1, 10), F(1, 3): F(1, 4), F(4, 5): F(9, 20)}
    q, m = distribution_moments(distribution)
    result = distribution_step((distribution,) * b, F(7, 10))
    assert sum(result.values()) == 1
    assert distribution_moments(result) == moment_step(q, m, F(7, 10), b)


def test_empty_and_separable_have_different_consumption():
    pair = {F(4, 5): F(1)}
    empty = distribution_step((pair, {None: F(1)}), F(1))
    separable = distribution_step((pair, {F(0): F(1)}), F(1))
    assert empty == pair
    assert distribution_moments(separable) == (F(1, 2), F(2, 5))


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_tree_distribution_and_moments(depth):
    c = F(4, 5)
    distribution = {F(1): F(1)}
    q = m = F(1)
    for _ in range(depth - 1):
        distribution = distribution_step((distribution,) * 2, c)
        q, m = moment_step(q, m, c, 2)
    root = distribution_step((distribution,) * 3, c)
    assert distribution_moments(root) == moment_step(q, m, c, 3)
    assert sum(root.values()) == 1


@pytest.mark.parametrize("c", [0.751, 0.76, 0.8, 0.9, 1.0])
def test_nonzero_fixed_point_and_physical_region(c):
    q, m = binary_nonzero_fixed_point(c)
    assert 0 <= m <= q <= 1
    assert np.allclose(moment_step(q, m, c, 2), (q, m), atol=2e-15)


def test_classical_bit_simulation_endpoints():
    present, quality, error = independent_bell_tree(np.random.default_rng(812), 20000, 3, 1, 2, 3)
    assert present.all() and (quality == 1).all() and not error.any()
    present, quality, error = independent_bell_tree(np.random.default_rng(813), 20000, 2, 0, 2, 3)
    assert not quality.any()
    assert abs(error[present].mean() - 0.5) < 0.03
