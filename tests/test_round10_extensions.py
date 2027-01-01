"""Tests for Round-10 rank-4 extensions and exact rational 4D Werner certificates."""
from __future__ import annotations

from fractions import Fraction as F
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.round10_rank4_extensions import (
    noisy_accumulator_step,
    verify_noisy_cnot_density_matrix,
    verify_output_vs_once_rotated_equivalence,
)
from results.round10_werner_cert.certify_werner import (
    invert_rational_4x4,
    map_point_exact,
)


def test_noisy_cnot_density_matrix_exact_closure():
    res = verify_noisy_cnot_density_matrix()
    assert res["checked_pairs_times_pg"] == 45
    assert res["max_off_bell_error"] < 1e-14
    assert res["max_weight_error"] < 1e-14


def test_output_vs_once_rotated_equivalence_on_werner_edges():
    res = verify_output_vs_once_rotated_equivalence()
    assert res["max_difference_over_50_layers"] < 1e-14


def test_repeated_dejmps_ideal_link_b_independent_fixed_point():
    """At w=1.0, repeated standard binary DEJMPS shares the exact same conditional
    fixed point across all b >= 2 when p_g > p_g^min."""
    conds = []
    for b in (2, 3, 5, 6):
        p = (1.0, 0.0, 0.0, 0.0)
        for _ in range(1500):
            p = noisy_accumulator_step(p, (1.0, 1.0, 1.0), b, pg=0.92, mode="repeated_dejmps")
        q = sum(p)
        assert q > 0.4
        conds.append(tuple(x / q for x in p))
    for c in conds[1:]:
        assert max(abs(a - d) for a, d in zip(conds[0], c)) < 1e-12


def test_round10_werner_certificates_json_and_exact_identities():
    cert_path = ROOT / "results" / "round10_werner_cert" / "werner_4d_certificates.json"
    data = json.loads(cert_path.read_text(encoding="utf-8"))
    certs = {c["label"]: c for c in data["certificates"]}
    assert set(certs) == {
        "b3_w0p92_cyclic_entangled",
        "b3_w0p92_hadamard_depolarized",
        "b3_w0p92_dejmps_depolarized",
        "b6_w0p90_cyclic_entangled",
    }

    # Verify exact rational invertibility of every reported P and strict contraction rho_k < 1
    for label, c in certs.items():
        P = [[F(v) for v in row] for row in c["similarity_matrix_P"]]
        invert_rational_4x4(P)
        assert 0.0 < c["k_step_P_norm_contraction_rho"] < 1.0
        assert all(m > 0.0 for m in c["inward_margins_decimal"])
        assert c["entry_depth_from_perfect_boundary"] >= 1

    # Verify depolarized exact fixed point (4/7, 0, 0, 0) at b=3
    for rot in ("hadamard", "dejmps"):
        fp = (F(4, 7), F(0), F(0), F(0))
        assert map_point_exact(fp, F(23, 25), 3, rot) == fp

    # Verify certified entanglement floors
    c3 = certs["b3_w0p92_cyclic_entangled"]
    assert min(c3["outer_union_F_bar_lower"], c3["prefix_F_bar_lower"]) > 0.8878
    assert min(c3["outer_union_convex_concurrence_lower"], c3["prefix_convex_concurrence_lower"]) > 0.5796

    c6 = certs["b6_w0p90_cyclic_entangled"]
    assert min(c6["outer_union_F_bar_lower"], c6["prefix_F_bar_lower"]) > 0.8469
    assert min(c6["outer_union_convex_concurrence_lower"], c6["prefix_convex_concurrence_lower"]) > 0.3348
    assert c6["outer_union_convex_concurrence_lower"] > 0.3976


def test_round10_rank4_extensions_summary_invariants():
    summary_path = ROOT / "results" / "round10_rank4_ext" / "summary.json"
    data = json.loads(summary_path.read_text(encoding="utf-8"))

    # Repeated DEJMPS thresholds strictly decrease across b = 2..8
    wcs = [r["w_c"] for r in data["repeated_dejmps_werner"]]
    assert len(wcs) == 7
    assert all(wcs[i] > wcs[i + 1] for i in range(len(wcs) - 1))
    assert 0.926 < wcs[0] < 0.927 and 0.842 < wcs[-1] < 0.844

    # Hadamard b=6 resonant window probe shows 0 heralded entanglement at depth 160 for w <= 0.92
    # and full survival immediately above threshold at w = 0.925
    d160 = {r["w"]: r for r in data["hadamard_b6_resonant_probe"] if r["depth"] == 160}
    for w in (0.9, 0.91, 0.92):
        assert d160[w]["heralded_ent_prob_max"] == 0.0
        assert d160[w]["heralded_conc_mean"] == 0.0
        assert d160[w]["F_bar_mean"] < 0.30
    assert d160[0.925]["heralded_ent_prob_mean"] > 0.60
    assert d160[0.925]["F_bar_mean"] > 0.88


def test_werner_curves_and_landscape_provenance_consistency():
    import csv

    curves_path = ROOT / "results" / "round9_rank4" / "werner_curves.csv"
    with curves_path.open(encoding="utf-8", newline="") as fh:
        curve_rows = list(csv.DictReader(fh))
    assert "hadamard_b6_tail64_avg" in curve_rows[0]
    assert "cyclic_b6_tail64_avg" in curve_rows[0]
    assert "hadamard_b5_tail64_avg" in curve_rows[0]

    land_path = ROOT / "results" / "round9_global_landscape" / "branch_landscape.csv"
    with land_path.open(encoding="utf-8", newline="") as fh:
        land_rows = {int(r["b"]): r for r in csv.DictReader(fh)}
    assert all(r["axis_regime"] != "chaotic" for r in land_rows.values())
    for r in land_rows.values():
        c_ab = float(r["c_abort_local"])
        c_th = float(r["c_abort_thinned"])
        assert c_th <= c_ab + 1e-15
        if abs(float(r["theta_opt"]) - 1.0) < 1e-12:
            assert abs(c_th - c_ab) < 1e-15
    assert abs(float(land_rows[25]["theta_opt"]) - 0.83) < 1e-9
    assert abs(float(land_rows[40]["theta_opt"]) - 0.845) < 1e-9
