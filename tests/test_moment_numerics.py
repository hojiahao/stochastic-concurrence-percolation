import numpy as np
import pytest

from src.stochastic_tree import moment_step, moment_step_stable


@pytest.mark.parametrize("b", range(2, 11))
def test_stable_kernel_matches_original_away_from_cancellation(b):
    rng = np.random.default_rng(20261231 + b)
    q = rng.uniform(.1, 1, 500)
    m = q * rng.uniform(.01, 1, 500)
    c = rng.uniform(.1, 1, 500)
    for observed, reference in zip(moment_step_stable(q, m, c, b),
                                   moment_step(q, m, c, b)):
        np.testing.assert_allclose(observed, reference, rtol=3e-13, atol=2e-15)


@pytest.mark.parametrize("b", (2, 3, 6, 10))
def test_tiny_mean_has_correct_nonzero_linear_response(b):
    q, m, c = .42, 1e-100, .8
    _, output = moment_step_stable(q, m, c, b)
    assert output > 0
    expected = b * c * (1-q/2)**(b-1)
    assert output / m == pytest.approx(expected, rel=3e-15)
