"""Explicit one-round, available-input, all-success purification on a tree.

None denotes no pair. A present separable pair has concurrence zero and is NOT
None. Disjoint child modules are independent; boundary nodes may act jointly,
as in the original root-to-meganode abstraction. This is a declared protocol,
not a unique reconstruction of the paper's degree-dilution closure.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import comb, prod

import numpy as np

Distribution = dict[Fraction | None, Fraction]


def purification_fraction(values: tuple[Fraction, ...]):
    """All-input sequential success event; abort and discard all on failure."""
    if not values:
        return Fraction(0), None
    positive = prod(((1 + x) / 2 for x in values), start=Fraction(1))
    negative = prod(((1 - x) / 2 for x in values), start=Fraction(1))
    probability = positive + negative
    return probability, (positive - negative) / probability


def distribution_step(children: tuple[Distribution, ...], edge_c: Fraction):
    """Complete finite-support enumeration, without probability truncation."""
    output = defaultdict(Fraction)
    for outcomes in product(*(tuple(d.items()) for d in children)):
        probability = prod((p for _, p in outcomes), start=Fraction(1))
        present = tuple(edge_c * x for x, _ in outcomes if x is not None)
        p_success, quality = purification_fraction(present)
        if p_success:
            output[quality] += probability * p_success
        if p_success < 1:
            output[None] += probability * (1 - p_success)
    return dict(output)


def distribution_moments(distribution: Distribution):
    q = sum((p for x, p in distribution.items() if x is not None), Fraction(0))
    m = sum((x * p for x, p in distribution.items() if x is not None), Fraction(0))
    return q, m


def moment_step(q, m, edge_c, branches: int):
    """Exact first-moment closure for independent identically distributed children.

    q=P(pair exists); m=E[concurrence * 1_pair]. Scalar or NumPy array inputs.
    This does not close the fidelity tail distribution.
    """
    ap = 1 - q / 2 + edge_c * m / 2
    am = 1 - q / 2 - edge_c * m / 2
    empty = (1 - q) ** branches
    return ap**branches + am**branches - 2 * empty, ap**branches - am**branches


def moment_step_stable(q, m, edge_c, branches: int):
    """Float kernel retaining a small positive mean near the zero-quality state.

    Expanding the odd part avoids subtracting nearly equal powers for m'.
    The original kernel remains available for exact Fraction arithmetic.
    """
    a, d = 1 - q / 2, edge_c * m / 2
    even = sum(comb(branches, j) * a**(branches-j) * d**j
               for j in range(0, branches + 1, 2))
    odd = sum(comb(branches, j) * a**(branches-j) * d**j
              for j in range(1, branches + 1, 2))
    return 2 * even - 2 * (1 - q)**branches, 2 * odd


def independent_bell_tree(rng, samples: int, depth: int, edge_c: float,
                          branches: int, root_degree: int | None = None):
    """Direct independent micro-event simulation, not population dynamics.

    Draw actual rank-2 Bell error bits on every physical edge. Swapping XORs
    them. The all-success parity event is equality of all available error bits.
    This samples success without calling the analytic purification probability.
    Return presence, herald-conditioned quality, and the actual output error bit.
    Every sample is a fresh disjoint finite tree.
    """
    if depth == 0:
        return (np.ones(samples, dtype=bool), np.ones(samples),
                np.zeros(samples, dtype=bool))
    count = branches if root_degree is None else root_degree
    masks, qualities, errors = [], [], []
    for _ in range(count):
        present, quality, error = independent_bell_tree(
            rng, samples, depth - 1, edge_c, branches)
        physical_error = rng.random(samples) < (1 - edge_c) / 2
        masks.append(present)
        qualities.append(edge_c * quality)
        errors.append(error ^ physical_error)
    masks = np.stack(masks)
    qualities = np.stack(qualities)
    errors = np.stack(errors)
    number = masks.sum(axis=0)
    bad = (masks & errors).sum(axis=0)
    present = (number > 0) & ((bad == 0) | (bad == number))
    with np.errstate(divide="ignore", invalid="ignore"):
        log_odds = np.arctanh(np.where(masks, qualities, 0)).sum(axis=0)
    quality = np.where(present, np.tanh(log_odds), 0.0)
    return present, quality, present & (bad > 0)


def binary_nonzero_fixed_point(c: float):
    """Algebraic fixed point; existence is not by itself a convergence proof."""
    if not 0.75 < c <= 1:
        return None
    return (2 * c - 1) / c, np.sqrt((2 * c - 1) * (4 * c - 3)) / c**2
