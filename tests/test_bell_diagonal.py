"""Unit tests for exact 4D rank-four Bell-diagonal closure and Round-9 certificates."""
from __future__ import annotations

from fractions import Fraction as F
import json
from pathlib import Path

import numpy as np

from src.bell_diagonal import (
    average_fidelity,
    bell_concurrence,
    bell_from_pauli,
    pauli_from_bell,
    purify_bell_diagonal,
    rank4_distribution_moments,
    rank4_distribution_step,
    rank4_moment_step,
    rank4_noniid_moment_step,
)
from src.stochastic_tree import moment_step

ROOT = Path(__file__).resolve().parents[1]


def test_pauli_bell_roundtrip():
    probs = (F(7, 10), F(1, 10), F(3, 20), F(1, 20))
    cz, cx, cy = pauli_from_bell(probs)
    assert bell_from_pauli(cz, cx, cy) == probs


def test_rank4_reduces_to_rank2_exact():
    """For rank-2 states (p_10 = p_11 = 0), (q, m_Z) must match src.stochastic_tree.moment_step exactly."""
    q = F(3, 5)
    m = F(2, 5)
    c = F(7, 10)
    for b in (2, 3, 5, 6):
        # Rank-2 state: c_Z = c, c_X = 1, c_Y = c; input moments: m_Z = m, m_X = q, m_Y = m
        q4, mz4, mx4, my4 = rank4_moment_step(q, m, q, m, (c, F(1), c), b, rotation="none")
        q2, m2 = moment_step(q, m, c, b)
        assert q4 == q2
        assert mz4 == m2
        assert mx4 == q2  # X-error stays zero -> c_X == 1 conditionally -> m_X == q
        assert my4 == m2


def test_rank4_noniid_exact_closure_all_rotations():
    d1 = {
        None: F(1, 4),
        (F(3, 4), F(1, 12), F(1, 12), F(1, 12)): F(1, 2),
        (F(1, 2), F(1, 5), F(1, 5), F(1, 10)): F(1, 4),
    }
    d2 = {
        None: F(1, 5),
        (F(4, 5), F(1, 10), F(1, 20), F(1, 20)): F(4, 5),
    }
    edge = (F(4, 5), F(3, 4), F(7, 10))
    for rot in ("none", "hadamard", "dejmps", "cyclic"):
        out = rank4_distribution_step((d1, d2), edge, rotation=rot)
        exact = rank4_distribution_moments(out)
        closed = rank4_noniid_moment_step(
            [rank4_distribution_moments(d1), rank4_distribution_moments(d2)],
            [edge, edge],
            rotation=rot,
        )
        assert exact == closed


def test_rank4_quantum_convexity_separation():
    """Verify exact rational example where average conditional state is separable yet heralded entanglement is positive."""
    rho_hi = (F(4, 5), F(1, 15), F(1, 15), F(1, 15))
    rho_lo = (F(1, 4), F(1, 4), F(1, 4), F(1, 4))
    d = {rho_hi: F(1, 3), rho_lo: F(2, 3)}
    out = rank4_distribution_step((d, d), (F(1), F(1), F(1)), rotation="none")
    q, mz, mx, my = rank4_distribution_moments(out)
    assert (q, mz, mx, my) == (F(1073, 2025), F(11, 45), F(121, 2025), F(121, 2025))
    f_bar = average_fidelity(q, mz, mx, my)
    assert f_bar == F(905, 2146) < F(1, 2)
    avg_bell = bell_from_pauli(mz / q, mx / q, my / q)
    assert bell_concurrence(avg_bell) == 0
    heralded_ent = sum((w for st, w in out.items() if st is not None and max(st) > F(1, 2)), F(0))
    heralded_c = sum((w * bell_concurrence(st) for st, w in out.items() if st is not None), F(0))
    assert heralded_ent == F(173, 2025)
    assert heralded_c == F(13, 225)


def test_reversal_certificates_present_and_valid():
    cert_path = ROOT / "results" / "round9_reversal" / "reversal_certificates.json"
    assert cert_path.is_file()
    data = json.loads(cert_path.read_text(encoding="utf-8"))
    assert data["b6_sequential_extinction"]["all_c_at_most"] == "107/200"
    assert data["b6_abort_persistence"]["all_c_at_least"] == "267/500"
    assert data["b3_sequential_persistence"]["all_c_at_least"] == "13/20"
    assert F(data["b6_sequential_extinction"]["one_step_contraction_margin"]) > 0
    assert F(data["b6_abort_persistence"]["perfect_boundary_inf_lower"]) > 0
    assert F(data["b3_sequential_persistence"]["perfect_boundary_inf_lower"]) > 0


def test_b3_global_upgrade_artifact():
    up_path = ROOT / "results" / "round9_global_landscape" / "b3_global_upgrade.json"
    assert up_path.is_file()
    data = json.loads(up_path.read_text(encoding="utf-8"))
    assert data["exact_critical_amplitude_m2_over_dc"] == "63281250/15647317"
    assert data["axis_derivative_at_qstar"] == "-3/7"
