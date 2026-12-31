"""Exact four-dimensional Pauli-moment closure for rank-four Bell-diagonal states.

Each present link carries a general Bell-diagonal two-qubit density operator
    rho = p_00 |Phi+><Phi+| + p_01 |Psi+><Psi+|
        + p_10 |Phi-><Phi-| + p_11 |Psi-><Psi-|,
parameterized by its three Pauli expectation values
    c_Z = Tr(rho (Z x Z))  = p_00 - p_01 + p_10 - p_11,
    c_X = Tr(rho (X x X))  = p_00 + p_01 - p_10 - p_11,
    c_Y = Tr(rho (-Y x Y)) = p_00 - p_01 - p_10 + p_11,
so that F = <Phi+|rho|Phi+> = (1 + c_Z + c_X + c_Y) / 4.

Under ideal Pauli-corrected entanglement swapping with an edge carrying
parameters (e_Z, e_X, e_Y), the conditional Pauli vector contracts elementwise:
    (c_Z, c_X, c_Y) -> (e_Z c_Z, e_X c_X, e_Y c_Y).

Under the available-input, abort-on-rejection bilateral-CNOT purification
instrument (control = pair 1, target = each subsequent pair, measuring targets
in the computational basis and accepting iff all target pairs agree), the
unnormalized Pauli moments
    q   = P(A),
    m_Z = E[c_Z 1_A],
    m_X = E[c_X 1_A],
    m_Y = E[c_Y 1_A]
close EXACTLY in four dimensions for arbitrary independent input distributions
over absence and rank-four Bell-diagonal states.

Optional bilateral Clifford permutations applied to each surviving module
output (such as the DEJMPS rotation swapping |Psi+> <-> |Phi->, which swaps
m_Z <-> m_X, or a cyclic permutation m_Z -> m_X -> m_Y -> m_Z) preserve exact
four-dimensional closure and enable simultaneous suppression of both bit-flip
and phase-flip errors.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from itertools import product
from math import prod
from typing import Iterable, Mapping, Sequence

BellProbs = tuple[Fraction, Fraction, Fraction, Fraction]
Rank4Distribution = dict[BellProbs | None, Fraction]


def pauli_from_bell(probs: Sequence) -> tuple:
    """Convert (p_00, p_01, p_10, p_11) to (c_Z, c_X, c_Y)."""
    p00, p01, p10, p11 = probs
    return (
        p00 - p01 + p10 - p11,
        p00 + p01 - p10 - p11,
        p00 - p01 - p10 + p11,
    )


def bell_from_pauli(c_z, c_x, c_y) -> tuple:
    """Convert (c_Z, c_X, c_Y) to (p_00, p_01, p_10, p_11)."""
    return (
        (1 + c_z + c_x + c_y) / 4,
        (1 - c_z + c_x - c_y) / 4,
        (1 + c_z - c_x - c_y) / 4,
        (1 - c_z - c_x + c_y) / 4,
    )


def bell_concurrence(probs: Sequence[float | Fraction]):
    """Exact Wootters concurrence of a Bell-diagonal state: max(0, 2 max(p) - 1)."""
    zero = Fraction(0) if isinstance(probs[0], Fraction) else 0.0
    return max(zero, 2 * max(probs) - 1)


def apply_clifford_pauli(m_z, m_x, m_y, rotation: str = "none"):
    """Apply a bilateral Clifford Bell-state permutation to (m_Z, m_X, m_Y).

    - "none":      identity (m_Z, m_X, m_Y).
    - "hadamard":  bilateral H x H, fixing |Phi+> and |Psi-> and swapping
                   |Psi+> <-> |Phi->, hence (m_Z, m_X, m_Y) -> (m_X, m_Z, m_Y).
    - "dejmps":    bilateral R_x(pi/2) x R_x(-pi/2), fixing |Phi+> and |Psi+>
                   and swapping |Phi-> <-> |Psi->, hence (m_Z, m_X, m_Y) -> (m_Y, m_X, m_Z).
    - "cyclic":    bilateral (S H) x (S^dag H), fixing |Phi+> and cycling
                   (m_Z, m_X, m_Y) -> (m_X, m_Y, m_Z).
    """
    if rotation == "none":
        return m_z, m_x, m_y
    if rotation == "hadamard":
        return m_x, m_z, m_y
    if rotation == "dejmps":
        return m_y, m_x, m_z
    if rotation == "cyclic":
        return m_x, m_y, m_z
    raise ValueError(f"Unknown rotation: {rotation}")


def apply_clifford_bell(probs: BellProbs, rotation: str = "none") -> BellProbs:
    """Apply the corresponding Bell-basis permutation to (p_00, p_01, p_10, p_11)."""
    p00, p01, p10, p11 = probs
    if rotation == "none":
        return (p00, p01, p10, p11)
    if rotation == "hadamard":
        return (p00, p10, p01, p11)
    if rotation == "dejmps":
        return (p00, p01, p11, p10)
    if rotation == "cyclic":
        return (p00, p11, p01, p10)
    raise ValueError(f"Unknown rotation: {rotation}")


def purify_bell_diagonal(states: Sequence[BellProbs], rotation: str = "none"):
    """Exact all-accept purification outcome for a nonempty tuple of Bell-diagonal states.

    Returns (p_accept, output_bell_probs) or (0, None) if p_accept == 0.
    Uses exact arithmetic when inputs are Fractions.
    """
    if not states:
        return Fraction(0), None
    one = Fraction(1) if isinstance(states[0][0], Fraction) else 1.0
    s0 = d0 = s1 = d1 = one
    for p00, p01, p10, p11 in states:
        s0 *= p00 + p10
        d0 *= p00 - p10
        s1 *= p01 + p11
        d1 *= p01 - p11
    half = Fraction(1, 2) if isinstance(one, Fraction) else 0.5
    p_acc = s0 + s1
    if p_acc == 0:
        return p_acc, None
    out = (
        half * (s0 + d0) / p_acc,
        half * (s1 + d1) / p_acc,
        half * (s0 - d0) / p_acc,
        half * (s1 - d1) / p_acc,
    )
    return p_acc, apply_clifford_bell(out, rotation=rotation)


def swap_bell_diagonal(state: BellProbs, edge_pauli: tuple) -> BellProbs:
    """Exact Pauli-corrected entanglement swapping with an edge having (e_Z, e_X, e_Y)."""
    cz, cx, cy = pauli_from_bell(state)
    ez, ex, ey = edge_pauli
    return bell_from_pauli(ez * cz, ex * cx, ey * cy)


def rank4_distribution_step(
    children: Sequence[Rank4Distribution],
    edge_pauli: tuple[Fraction, Fraction, Fraction],
    rotation: str = "none",
) -> Rank4Distribution:
    """Complete exact rational distribution propagation for rank-four Bell-diagonal trees."""
    output: dict[BellProbs | None, Fraction] = defaultdict(Fraction)
    for outcomes in product(*(tuple(d.items()) for d in children)):
        weight = prod((p for _, p in outcomes), start=Fraction(1))
        present = tuple(
            swap_bell_diagonal(st, edge_pauli)
            for st, _ in outcomes
            if st is not None
        )
        if not present:
            output[None] += weight
            continue
        p_acc, out_state = purify_bell_diagonal(present, rotation=rotation)
        if p_acc:
            output[out_state] += weight * p_acc
        if p_acc < 1:
            output[None] += weight * (1 - p_acc)
    return {k: v for k, v in output.items() if v}


def rank4_distribution_moments(dist: Rank4Distribution):
    """Return exact (q, m_Z, m_X, m_Y) from a rank-four distribution."""
    q = mz = mx = my = Fraction(0)
    for st, weight in dist.items():
        if st is None:
            continue
        cz, cx, cy = pauli_from_bell(st)
        q += weight
        mz += weight * cz
        mx += weight * cx
        my += weight * cy
    return q, mz, mx, my


def rank4_moment_step(
    q,
    m_z,
    m_x,
    m_y,
    edge_pauli: tuple,
    branches: int,
    rotation: str = "none",
):
    """Exact 4D closed Pauli-moment recursion for i.i.d. rank-four Bell-diagonal children.

    Supports float, Fraction, mpmath, or SymPy inputs.
    """
    ez, ex, ey = edge_pauli
    yz, yx, yy = ez * m_z, ex * m_x, ey * m_y
    half = Fraction(1, 2) if isinstance(q, Fraction) else 0.5

    ap = 1 - half * q + half * yz
    am = 1 - half * q - half * yz
    bp = 1 - q + half * (yx + yy)
    bm = 1 - q + half * (yx - yy)
    empty = (1 - q) ** branches

    q_out = ap**branches + am**branches - 2 * empty
    mz_out = ap**branches - am**branches
    mx_out = bp**branches + bm**branches - 2 * empty
    my_out = bp**branches - bm**branches
    mz_rot, mx_rot, my_rot = apply_clifford_pauli(mz_out, mx_out, my_out, rotation=rotation)
    return q_out, mz_rot, mx_rot, my_rot


def rank4_noniid_moment_step(
    children_moments: Iterable[tuple],
    edge_paulis: Iterable[tuple],
    rotation: str = "none",
):
    """Exact 4D closed Pauli-moment formula for independent, nonidentical children."""
    one = Fraction(1)
    ap = am = bp = bm = empty = None
    for (q_i, mz_i, mx_i, my_i), (ez_i, ex_i, ey_i) in zip(children_moments, edge_paulis):
        half = Fraction(1, 2) if isinstance(q_i, Fraction) else 0.5
        yz, yx, yy = ez_i * mz_i, ex_i * mx_i, ey_i * my_i
        if ap is None:
            ap = 1 - half * q_i + half * yz
            am = 1 - half * q_i - half * yz
            bp = 1 - q_i + half * (yx + yy)
            bm = 1 - q_i + half * (yx - yy)
            empty = 1 - q_i
        else:
            ap *= 1 - half * q_i + half * yz
            am *= 1 - half * q_i - half * yz
            bp *= 1 - q_i + half * (yx + yy)
            bm *= 1 - q_i + half * (yx - yy)
            empty *= 1 - q_i
    if ap is None:
        return (0, 0, 0, 0)
    q_out = ap + am - 2 * empty
    mz_out = ap - am
    mx_out = bp + bm - 2 * empty
    my_out = bp - bm
    mz_rot, mx_rot, my_rot = apply_clifford_pauli(mz_out, mx_out, my_out, rotation=rotation)
    return q_out, mz_rot, mx_rot, my_rot


def average_fidelity(q, m_z, m_x, m_y):
    """Conditional average singlet/Phi+ fidelity F_bar = (1 + (m_Z + m_X + m_Y)/q)/4."""
    return (1 + (m_z + m_x + m_y) / q) / 4
