"""One-shot protocol variants on the same independent physical input branches.

No new entangled pairs are generated after a local purification failure.  The
sequential variant can reuse untouched inputs; the abort variant discards them.
None denotes an absent pair, not a present pair of zero concurrence.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import comb, prod

from src.stochastic_tree import Distribution, purification_fraction


def _check_branches(branches: int) -> None:
    if not isinstance(branches, int) or isinstance(branches, bool) or branches < 1:
        raise ValueError("branches must be a positive integer")


def combine_moments(q_a, m_a, q_b, m_b):
    """Independent two-input parity purification, bypassing absent inputs.

    m_a and m_b already include any physical incoming-edge contraction.
    Scalar, Fraction and NumPy-array arithmetic are supported.
    """
    return (
        q_a + q_b - 3 * q_a * q_b / 2 + m_a * m_b / 2,
        m_a * (1 - q_b / 2) + m_b * (1 - q_a / 2),
    )


def sequential_moment_step(q, m, edge_c, branches: int):
    """IID children; left-to-right recovery using each input at most once."""
    _check_branches(branches)
    q_acc, m_acc = q * 0, m * 0
    incoming_m = edge_c * m
    for _ in range(branches):
        q_acc, m_acc = combine_moments(q_acc, m_acc, q, incoming_m)
    return q_acc, m_acc


def required_moment_step(q, m, edge_c, branches: int):
    """All b inputs must exist, and every purification operation must succeed."""
    _check_branches(branches)
    incoming_m = edge_c * m
    positive = ((q + incoming_m) / 2) ** branches
    negative = ((q - incoming_m) / 2) ** branches
    # Odd-power expansion avoids subtracting near-equal powers when m is tiny.
    mean = sum((comb(branches, j) * q ** (branches - j) * incoming_m ** j
                for j in range(1, branches + 1, 2)), m * 0) / 2 ** (branches - 1)
    return positive + negative, mean


def combine_distributions(left: Distribution, right: Distribution) -> Distribution:
    """Exact two-input kernel with rational probabilities and qualities."""
    out = defaultdict(Fraction)
    for x, px in left.items():
        for y, py in right.items():
            weight = px * py
            if x is None:
                out[y] += weight
            elif y is None:
                out[x] += weight
            else:
                probability = (1 + x * y) / 2
                quality = (x + y) / (1 + x * y)
                out[quality] += weight * probability
                out[None] += weight * (1 - probability)
    return {quality: weight for quality, weight in out.items() if weight}


def sequential_distribution_step(children: tuple[Distribution, ...],
                                 edge_c: Fraction) -> Distribution:
    """Exact distribution, preserving unconsumed inputs after a failed pairwise step."""
    _check_branches(len(children))
    accumulator = {None: Fraction(1)}
    for child in children:
        incoming = defaultdict(Fraction)
        for quality, weight in child.items():
            incoming[None if quality is None else edge_c * quality] += weight
        accumulator = combine_distributions(accumulator, dict(incoming))
    return accumulator


def required_distribution_step(children: tuple[Distribution, ...],
                               edge_c: Fraction) -> Distribution:
    """Exact all-required-input distribution; missing one input aborts the module."""
    _check_branches(len(children))
    out = defaultdict(Fraction)
    for outcomes in product(*(tuple(child.items()) for child in children)):
        weight = prod((p for _, p in outcomes), start=Fraction(1))
        if any(quality is None for quality, _ in outcomes):
            out[None] += weight
            continue
        qualities = tuple(edge_c * quality for quality, _ in outcomes)
        probability, quality = purification_fraction(qualities)
        out[quality] += weight * probability
        out[None] += weight * (1 - probability)
    return {quality: weight for quality, weight in out.items() if weight}


def hidden_label_combine(a: int, b: int) -> int:
    """Hidden Bell labels +/-1, absence 0; not an observable controller action."""
    if a not in (-1, 0, 1) or b not in (-1, 0, 1):
        raise ValueError("hidden labels must be -1, 0, or +1")
    return (a + b > 0) - (a + b < 0)


def hidden_label_reduce(labels: tuple[int, ...], protocol: str) -> int:
    """Deterministic truth-table implementation, independent of probability formulas."""
    if not labels or any(label not in (-1, 0, 1) for label in labels):
        raise ValueError("supply at least one valid hidden label")
    if protocol == "sequential":
        accumulator = 0
        for label in labels:
            accumulator = hidden_label_combine(accumulator, label)
        return accumulator
    if protocol not in ("available_abort", "required"):
        raise ValueError("unknown protocol")
    if protocol == "required" and 0 in labels:
        return 0
    present = tuple(label for label in labels if label != 0)
    return present[0] if present and len(set(present)) == 1 else 0
