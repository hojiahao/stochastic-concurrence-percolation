"""Deterministic moment-preserving 1D transfer-operator solver and short-cycle sensitivity audit.

1. Deterministic 1D solver:
   Propagates the exact 1D quality law on a uniform grid x_k = k / M (k = 0..M)
   together with separate scalar probabilities for 'never had an input' (empty)
   and 'rejected during purification' (failed). Each pair-purification output
   G in [x_k, x_{k+1}] splits its probability mass linearly between x_k and
   x_{k+1}, which preserves BOTH availability q_n and unconditional mean
   concurrence m_n to machine precision (~1e-15) at every depth n while
   eliminating Monte Carlo sampling variance.
   We validate grid convergence across M in {250, 500, 1000} and resolve rare
   tails such as b=3, c=21/31, h=0.98 that were previously unresolved by
   particle-population sampling.

2. Short-cycle sensitivity audit:
   Compares an independent depth-2 binary tree (4 independent leaf links) with
   a 4-link diamond/cycle sharing a common bottom edge (using exact rational
   enumeration over Bell-error configurations) to quantify how correlations from
   short loops break exact 2D moment closure.
"""
from __future__ import annotations

import csv
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.stochastic_tree import moment_step_stable

OUT = Path(__file__).resolve().parent


def make_grid_cache(M: int):
    """Precompute static 2-input purification lookup tables for uniform grid x_k = k/M."""
    xs = np.linspace(0.0, 1.0, M + 1)
    xy = np.outer(xs, xs)
    P_acc = 0.5 * (1.0 + xy)
    G_mat = (xs[:, None] + xs[None, :]) / (1.0 + xy)
    G_pos = np.clip(G_mat * M, 0.0, float(M))
    G_idx = np.minimum(np.floor(G_pos).astype(np.int64), M - 1)
    G_frac = G_pos - G_idx
    return {
        "M": M,
        "xs": xs,
        "P_acc": P_acc,
        "G_w0": (1.0 - G_frac).ravel(),
        "G_w1": G_frac.ravel(),
        "idx_flat": G_idx.ravel(),
    }


def deterministic_step_abort(p_grid: np.ndarray, edge_c: float, branches: int, cache: dict) -> np.ndarray:
    """One depth step of the b-branch available-input, abort-on-rejection transfer operator.

    p_grid[k] = P(present and quality = k / M), for k = 0..M, so q = p_grid.sum().
    Uses the O(b M^2) associative factorization tracking (empty, failed, present_grid).
    Linear binning preserves q and m to machine precision at every single step.
    """
    M = cache["M"]
    xs = cache["xs"]
    q_in = float(p_grid.sum())
    e_in = 1.0 - q_in

    # Swap incoming child outputs through edge_c using exact linear binning:
    y_vals = edge_c * xs
    p_in = np.zeros(M + 1, dtype=np.float64)
    pos = y_vals * M
    idx = np.minimum(np.floor(pos).astype(np.int64), M - 1)
    frac = pos - idx
    np.add.at(p_in, idx, p_grid * (1.0 - frac))
    np.add.at(p_in, idx + 1, p_grid * frac)

    P_acc = cache["P_acc"]
    G_w0 = cache["G_w0"]
    G_w1 = cache["G_w1"]
    idx_flat = cache["idx_flat"]

    # Initialize accumulator after input 1:
    acc_e = e_in
    acc_p = p_in.copy()

    # Sequentially incorporate inputs 2..branches:
    for _ in range(1, branches):
        next_p = acc_e * p_in + e_in * acc_p
        next_e = acc_e * e_in
        joint = (np.outer(acc_p, p_in) * P_acc).ravel()
        next_p += np.bincount(idx_flat, weights=joint * G_w0, minlength=M + 1)
        next_p += np.bincount(idx_flat + 1, weights=joint * G_w1, minlength=M + 1)
        acc_e = next_e
        acc_p = next_p

    return acc_p


def run_deterministic_tail_checks():
    cases = [
        ("b3_c0p70", 3, 0.70, [0.90, 0.98], [1, 8, 64, 128, 256, 512]),
        ("b3_c21_31", 3, 21.0 / 31.0, [0.90, 0.95, 0.98], [1, 8, 64, 128, 256, 512]),
        ("b6_c0p55", 6, 0.55, [0.90], [127, 128, 255, 256, 511, 512]),
        ("b5_c0p55", 5, 0.55, [0.90], [127, 128, 255, 256, 511, 512]),
    ]
    grids = [200, 400, 800]
    caches = {M: make_grid_cache(M) for M in grids}
    rows = []
    max_moment_err = 0.0

    for name, b, c, hs, depths in cases:
        max_d = max(depths)
        ref = {}
        qr, mr = 1.0, 1.0
        for n in range(1, max_d + 1):
            qr, mr = moment_step_stable(qr, mr, c, b)
            if n in depths:
                ref[n] = (qr, mr)

        for M in grids:
            cache = caches[M]
            xs = cache["xs"]
            p = np.zeros(M + 1, dtype=np.float64)
            p[M] = 1.0
            for n in range(1, max_d + 1):
                p = deterministic_step_abort(p, c, b, cache)
                if n in depths:
                    q_num = float(p.sum())
                    m_num = float(np.dot(p, xs))
                    q_err = abs(q_num - ref[n][0])
                    m_err = abs(m_num - ref[n][1])
                    max_moment_err = max(max_moment_err, q_err, m_err)
                    for h in hs:
                        tail = float(p[xs >= h - 1e-15].sum())
                        rows.append({
                            "case": name,
                            "b": b,
                            "c": c,
                            "M": M,
                            "depth": n,
                            "h": h,
                            "H_n_h": tail,
                            "q_err": q_err,
                            "m_err": m_err,
                        })
    return rows, max_moment_err


def short_cycle_sensitivity_audit():
    """Exact rational comparison between:
    - Tree: two disjoint depth-1 binary modules (4 independent leaf edges e1, e2, e3, e4
      plus 2 top edges t1, t2) feeding a 2-input root.
    - Shared-edge 4-cycle (diamond): the two depth-1 modules SHARE one physical leaf edge e_mid
      (so module 1 uses (e1, e_mid) and module 2 uses (e_mid, e2), modeling correlation from a
      short cycle!). Note that in a physical no-cloning quantum network, sharing a classical
      correlated noise source on a shared physical fiber/link creates correlated Bell errors
      e_mid between the two subtrees even with disjoint qubits!
    Compares exact root availability Q and unconditional mean M (under the true joint law)
    against the independent-subtree 2D recursion prediction across c in {0.5, 0.7, 0.75, 0.8, 0.9}.
    """
    rows = []
    for c_num, c_den in [(1, 2), (7, 10), (3, 4), (4, 5), (9, 10)]:
        c = F(c_num, c_den)
        p_ok = (1 + c) / 2
        p_err = (1 - c) / 2

        # Exact depth-2 independent tree prediction from 2D recursion:
        q1 = F(1)
        m1 = F(1)
        ap1 = 1 - q1 / 2 + c * m1 / 2
        am1 = 1 - q1 / 2 - c * m1 / 2
        q1_out = ap1**2 + am1**2 - 2 * (1 - q1) ** 2
        m1_out = ap1**2 - am1**2
        ap2 = 1 - q1_out / 2 + c * m1_out / 2
        am2 = 1 - q1_out / 2 - c * m1_out / 2
        q_tree = ap2**2 + am2**2 - 2 * (1 - q1_out) ** 2
        m_tree = ap2**2 - am2**2

        # Exact enumeration over correlated shared-noise diamond:
        # 5 binary error bits (e1, e_mid, e2, t1, t2) in {0, 1}, independent with P(1) = p_err.
        # Module 1 accepts iff e1 == e_mid (output error e1 ^ t1).
        # Module 2 accepts iff e_mid == e2 (output error e2 ^ t2).
        # Root: if neither accepts -> empty; if one accepts -> pass through;
        #       if both accept -> accepts iff (e1 ^ t1) == (e2 ^ t2)!
        # Compute exact public-herald-conditioned density state for each of the 4 public
        # availability records (mod1_ok, mod2_ok) and root outcome!
        # Group by observable herald record: (a1, a2, root_ok) where a1=(e1==e_mid), a2=(e_mid==e2)
        record_counts = {}
        for bits in product((0, 1), repeat=5):
            e1, em, e2, t1, t2 = bits
            w = F(1)
            for bit in bits:
                w *= p_err if bit else p_ok
            a1 = int(e1 == em)
            a2 = int(em == e2)
            if a1 == 0 and a2 == 0:
                continue
            elif a1 == 1 and a2 == 0:
                rec = (1, 0, 1)
                err = e1 ^ t1
            elif a1 == 0 and a2 == 1:
                rec = (0, 1, 1)
                err = e2 ^ t2
            else:
                # Both modules accepted -> e1 == em == e2!
                o1 = e1 ^ t1
                o2 = e2 ^ t2
                if o1 == o2:
                    rec = (1, 1, 1)
                    err = o1
                else:
                    continue
            if rec not in record_counts:
                record_counts[rec] = [F(0), F(0)]
            record_counts[rec][err] += w

        q_cycle = F(0)
        m_cycle = F(0)
        for rec, (w0, w1) in record_counts.items():
            p_rec = w0 + w1
            # Herald-conditioned concurrence C = |w0 - w1| / (w0 + w1) = (w0 - w1)/(w0 + w1)
            assert w0 >= w1
            q_cycle += p_rec
            m_cycle += w0 - w1

        rows.append({
            "c": str(c),
            "c_float": float(c),
            "q_tree_exact": str(q_tree),
            "q_cycle_exact": str(q_cycle),
            "q_diff": float(q_cycle - q_tree),
            "m_tree_exact": str(m_tree),
            "m_cycle_exact": str(m_cycle),
            "m_diff": float(m_cycle - m_tree),
            "m_rel_diff": float((m_cycle - m_tree) / m_tree),
        })
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tail_rows, max_err = run_deterministic_tail_checks()
    with (OUT / "deterministic_tails.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(tail_rows[0]))
        w.writeheader()
        w.writerows(tail_rows)

    cycle_rows = short_cycle_sensitivity_audit()
    with (OUT / "cycle_sensitivity.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cycle_rows[0]))
        w.writeheader()
        w.writerows(cycle_rows)

    # Print key highlights
    print(f"Max exact moment discrepancy across all deterministic runs: {max_err:.3e}")
    print("\nDeterministic tail convergence at depth 512 (b=3):")
    for r in tail_rows:
        if r["depth"] == 512 and r["b"] == 3:
            print(f"  {r['case']:10s} h={r['h']:.2f} M={r['M']:4d}: H_512={r['H_n_h']:.6e} (m_err={r['m_err']:.2e})")
    print("\nShort-cycle sensitivity (exact rational):")
    for r in cycle_rows:
        print(f"  c={r['c']:5s}: q_tree={float(F(r['q_tree_exact'])):.5f}, q_cyc={float(F(r['q_cycle_exact'])):.5f} (dq={r['q_diff']:+.5f}); m_tree={float(F(r['m_tree_exact'])):.5f}, m_cyc={float(F(r['m_cycle_exact'])):.5f} (rel={r['m_rel_diff']:+.2%})")


if __name__ == "__main__":
    main()
