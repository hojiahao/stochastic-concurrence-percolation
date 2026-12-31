"""Independent algebra and published-value checks for the baseline."""

import numpy as np
import pytest

from src.self_averaging import (TABLE3, cavity_step, finite_depth, parallel_real,
                                purification_probability, root_s46, root_s47, threshold)


@pytest.mark.parametrize("degree", list(TABLE3))
def test_published_threshold_rounding_and_tangency(degree):
    result = threshold(degree)
    assert abs(result["threshold"] - TABLE3[degree]) <= 5.0001e-5
    assert abs(result["fixed_point_residual"]) < 1e-12
    assert abs(result["cavity_derivative"] - 1) < 2e-6


@pytest.mark.parametrize("count", [1, 2, 3, 5, 10])
def test_integer_parallel_agrees_with_product_formula(count):
    y = np.linspace(0, 1, 101)
    expected = ((1+y)**count - (1-y)**count) / ((1+y)**count + (1-y)**count)
    np.testing.assert_allclose(parallel_real(y, count), expected, atol=1e-14)
    np.testing.assert_allclose(purification_probability(y, count),
                               ((1+y)**count+(1-y)**count)/2**count, atol=1e-14)


def test_one_layer_root_uses_degree_not_excess_degree():
    c, k = .7, 4
    expected = parallel_real(c, k * purification_probability(c, k))
    assert finite_depth(c, k, 1) == expected
    assert abs(float(expected - cavity_step(1, c, k))) > 1e-4


def test_two_layers_match_s46_explicit_recursion():
    c, k = .85, 3
    y1 = parallel_real(c, 2 * purification_probability(c, 2))
    expected = parallel_real(c*y1, 3 * purification_probability(c*y1, 3))
    assert finite_depth(c, k, 2) == expected


def test_root_conventions_must_not_be_conflated():
    result = threshold(3)
    x, c = result["critical_cavity"], result["threshold"]
    y = c*x
    np.testing.assert_allclose(root_s47(x, c, 3),
                               parallel_real(y, 1+2*purification_probability(y, 2)), atol=1e-12)
    assert abs(float(root_s46(x, c, 3) - root_s47(x, c, 3))) > .01


def test_endpoints_remain_exact():
    for k in TABLE3:
        np.testing.assert_array_equal(finite_depth([0, 1], k, 512), [0, 1])
