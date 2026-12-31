from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import prod

import numpy as np
import pytest

from src.protocol_variants import (
    combine_distributions, combine_moments, hidden_label_combine,
    hidden_label_reduce, required_distribution_step, required_moment_step,
    sequential_distribution_step, sequential_moment_step,
)
from src.stochastic_tree import distribution_moments, distribution_step, moment_step


def _hidden_moments(children, edge_c, protocol):
    """Independent enumeration over input presence, quality and actual Bell errors."""
    alternatives = []
    for child in children:
        choices = []
        for quality, probability in child.items():
            if quality is None:
                choices.append((0, probability))
            else:
                for sign in (-1, 1):
                    choices.append((sign, probability * (1 + sign * edge_c * quality) / 2))
        alternatives.append(choices)
    q_out, m_out = F(0), F(0)
    for realization in product(*alternatives):
        weight = prod((p for _, p in realization), start=F(1))
        label = hidden_label_reduce(tuple(x for x, _ in realization), protocol)
        q_out += weight * (label != 0)
        m_out += weight * label
    return q_out, m_out


def _conditioned_truth_distribution(qualities, protocol):
    """Recover output quality by conditioning Bell labels on observable parity records.

    No analytic purification probability or posterior formula is used here.
    """
    records = defaultdict(lambda: [F(0), F(0), F(0)])
    for labels in product((-1, 1), repeat=len(qualities)):
        weight = prod(((1 + sign * quality) / 2
                       for sign, quality in zip(labels, qualities)), start=F(1))
        record, accumulator = [], 0
        for label in labels:
            if accumulator == 0:
                record.append("take")
                accumulator = label
            elif accumulator == label:
                record.append("match")
            else:
                record.append("mismatch")
                accumulator = 0
                if protocol != "sequential":
                    break
        bucket = records[tuple(record)]
        bucket[0] += weight
        bucket[1] += weight * (accumulator != 0)
        bucket[2] += weight * accumulator
    distribution = defaultdict(F)
    for probability, present, signed in records.values():
        if probability == 0:
            continue
        assert present in (F(0), probability)
        quality = signed / present if present else None
        distribution[quality] += probability
    return dict(distribution)


@pytest.mark.parametrize("a,b", product((-1, 0, 1), repeat=2))
def test_two_input_truth_table_is_binary_fitch(a, b):
    symbols = {0: frozenset((0, 1)), 1: frozenset((0,)), -1: frozenset((1,))}
    inverse = {value: key for key, value in symbols.items()}
    first, second = symbols[a], symbols[b]
    fitch = first & second or first | second
    assert hidden_label_combine(a, b) == inverse[fitch]


@pytest.mark.parametrize("branches", [1, 2, 3, 4])
@pytest.mark.parametrize("protocol", ["sequential", "available_abort", "required"])
def test_exact_moments_against_independent_hidden_truth_enumeration(branches, protocol):
    child = {None: F(1, 5), F(0): F(1, 10), F(1, 3): F(1, 4), F(4, 5): F(9, 20)}
    children, c = (child,) * branches, F(7, 10)
    q, m = distribution_moments(child)
    distributions = {
        "sequential": sequential_distribution_step,
        "available_abort": distribution_step,
        "required": required_distribution_step,
    }
    moments = {
        "sequential": sequential_moment_step,
        "available_abort": moment_step,
        "required": required_moment_step,
    }
    output = distributions[protocol](children, c)
    assert sum(output.values()) == 1
    assert distribution_moments(output) == moments[protocol](q, m, c, branches)
    assert distribution_moments(output) == _hidden_moments(children, c, protocol)


@pytest.mark.parametrize("qualities", [
    (F(1, 5), F(3, 5), F(4, 5)),
    (F(0), F(1, 3), F(2, 3), F(1)),
    (F(3, 5),) * 3, (F(3, 5),) * 4,
])
@pytest.mark.parametrize("protocol", ["sequential", "available_abort", "required"])
def test_full_quality_distribution_against_conditioned_parity_records(qualities, protocol):
    children = tuple({quality: F(1)} for quality in qualities)
    fn = {"sequential": sequential_distribution_step,
          "available_abort": distribution_step,
          "required": required_distribution_step}[protocol]
    actual = {x: p for x, p in fn(children, F(1)).items() if p}
    assert actual == _conditioned_truth_distribution(qualities, protocol)


def test_heterogeneous_two_input_moments():
    left = {None: F(1, 3), F(1, 5): F(2, 3)}
    right = {None: F(1, 7), F(0): F(1, 7), F(4, 5): F(5, 7)}
    assert distribution_moments(combine_distributions(left, right)) == combine_moments(
        *distribution_moments(left), *distribution_moments(right))


def test_heterogeneous_order_matters_and_separable_is_not_missing():
    inputs = ({F(1, 5): F(1)}, {F(2, 5): F(1)}, {F(4, 5): F(1)})
    assert sequential_distribution_step(inputs, F(1)) != sequential_distribution_step(inputs[::-1], F(1))
    assert combine_distributions({None: F(1)}, inputs[0]) == inputs[0]
    assert combine_distributions({F(0): F(1)}, inputs[0]) != inputs[0]


def test_explicit_three_label_counterexample():
    labels = (1, -1, 1)
    assert hidden_label_reduce(labels, "sequential") == 1
    assert hidden_label_reduce(labels, "available_abort") == 0
    assert hidden_label_reduce(labels, "required") == 0
    assert hidden_label_reduce((1, 1, -1), "sequential") == 0


@pytest.mark.parametrize("branches", [2, 3, 4, 7])
def test_numpy_batch_matches_scalar_evaluation(branches):
    q = np.array([0.0, 0.25, 0.7, 1.0])
    m = q * np.array([0.0, 0.3, 0.6, 1.0])
    for kernel in (sequential_moment_step, required_moment_step):
        batch = np.stack(kernel(q, m, 0.8, branches), axis=-1)
        scalar = np.array([kernel(a, b, 0.8, branches) for a, b in zip(q, m)])
        assert np.allclose(batch, scalar, rtol=0, atol=1e-15)


@pytest.mark.parametrize("kernel", [sequential_moment_step, required_moment_step])
@pytest.mark.parametrize("branches", [0, -1, 1.5, True])
def test_invalid_branch_counts(kernel, branches):
    with pytest.raises(ValueError):
        kernel(F(1), F(1), F(1, 2), branches)


def test_required_small_mean_and_contraction_bound():
    q, m, c = 0.8, 1e-100, 0.9
    assert required_moment_step(q, m, c, 4)[1] > 0
    for b, q, m, c in product(range(1, 11), [F(0), F(2, 3), F(1)],
                              [F(0), F(1, 4), F(2, 3)], [F(0), F(4, 5), F(1)]):
        if m <= q:
            assert required_moment_step(q, m, c, b)[1] <= c * m
