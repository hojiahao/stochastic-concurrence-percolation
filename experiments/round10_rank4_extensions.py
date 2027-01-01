"""Round-10 extensions for rank-four Bell-diagonal stochastic purification:

1. Exact density-operator verification of Briegel-Dur bilateral two-qubit
   depolarizing CNOT gate noise (depolarizing parameter p_g) preserving exact 4D closure.
2. Finite-depth (20,000-layer, no early stopping) Werner-state thresholds w_c(b) across b = 2..8 for repeated
   standard binary DEJMPS (eq:bell-dejmps-accumulator), plus equivalence check
   between per-layer output rotation and once-rotated input batch on Werner edges.
3. Maximum tolerable CNOT gate error eps_g^max = 1 - p_g^max across b = 2..8
   and rotations at w = 1.0 (ideal links) and w = 0.95.
4. Full rank-4 particle-population probe (N = 65536, 4 independent runs) of the
   Hadamard b = 6 separable-resonance window w in {0.90, 0.91, 0.92, 0.925},
   measuring both conditional average fidelity F_bar and record-resolved
   heralded entanglement probability H_n(F > 1/2) & mean concurrence E[C 1_A].
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bell_diagonal import average_fidelity, bell_from_pauli, pauli_from_bell, rank4_moment_step

OUT = ROOT / "results" / "round10_rank4_ext"

I4 = np.eye(4, dtype=complex)
BELL_VECS = [
    np.array([1, 0, 0, 1], complex) / np.sqrt(2),
    np.array([0, 1, 1, 0], complex) / np.sqrt(2),
    np.array([1, 0, 0, -1], complex) / np.sqrt(2),
    np.array([0, 1, -1, 0], complex) / np.sqrt(2),
]
PROJS = [np.outer(v, v.conj()) for v in BELL_VECS]


def f2_bell(a, b):
    """Exact accepted bilateral-CNOT substate map on unnormalized Bell weights."""
    return (
        a[0] * b[0] + a[2] * b[2],
        a[1] * b[1] + a[3] * b[3],
        a[0] * b[2] + a[2] * b[0],
        a[1] * b[3] + a[3] * b[1],
    )


def f2_noisy_bell(a, b, pg: float):
    """Exact accepted substate map under bilateral two-qubit depolarizing CNOT noise p_g."""
    f = f2_bell(a, b)
    qa = sum(a)
    qb = sum(b)
    dep = (1.0 - pg * pg) * qa * qb / 8.0
    pg2 = pg * pg
    return tuple(pg2 * fi + dep for fi in f)


def perm_bell(p, rotation: str):
    p0, p1, p2, p3 = p
    if rotation == "none":
        return (p0, p1, p2, p3)
    if rotation == "hadamard":
        return (p0, p2, p1, p3)
    if rotation == "dejmps":
        return (p0, p1, p3, p2)
    if rotation == "cyclic":
        return (p0, p3, p1, p2)
    raise ValueError(rotation)


def noisy_accumulator_step(p_sub, edge_pauli, branches: int, pg: float = 1.0,
                           mode: str = "output", rotation: str = "cyclic"):
    """Exact 4D Bell-weight accumulator with optional depolarizing CNOT fidelity p_g.

    Modes:
    - "output":            ordinary bilateral-CNOT batch, then apply `rotation` to output.
    - "once_rotated":      apply `rotation` to each incoming swapped child, then ordinary batch.
    - "repeated_dejmps":   standard binary DEJMPS (apply `dejmps` rotation to both operands
                           before EVERY pairwise CNOT; singletons pass unrotated).
    """
    q_in = sum(p_sub)
    if q_in <= 0.0:
        return (0.0, 0.0, 0.0, 0.0)
    mz, mx, my = pauli_from_bell(p_sub)
    ez, ex, ey = edge_pauli
    # Swapping contracts Pauli expectations while preserving trace q_in:
    p_sw = (
        0.25 * (q_in + ez * mz + ex * mx + ey * my),
        0.25 * (q_in - ez * mz + ex * mx - ey * my),
        0.25 * (q_in + ez * mz - ex * mx - ey * my),
        0.25 * (q_in - ez * mz - ex * mx + ey * my),
    )
    if mode == "once_rotated":
        p_in = perm_bell(p_sw, rotation)
    else:
        p_in = p_sw

    a = (0.0, 0.0, 0.0, 0.0)
    e0 = 1.0
    for _ in range(branches):
        if mode == "repeated_dejmps":
            comb = f2_noisy_bell(perm_bell(a, "dejmps"), perm_bell(p_in, "dejmps"), pg)
        else:
            comb = f2_noisy_bell(a, p_in, pg)
        a = tuple((1.0 - q_in) * a[i] + e0 * p_in[i] + comb[i] for i in range(4))
        e0 *= (1.0 - q_in)

    if mode == "output":
        a = perm_bell(a, rotation)
    return a


def verify_noisy_cnot_density_matrix():
    """Verify exact bilinear noisy-CNOT formula against 4-qubit density matrices."""
    def cnot4(ctrl, tgt):
        u = np.zeros((16, 16), complex)
        for col in range(16):
            row = col ^ (1 << (3 - tgt)) if col & (1 << (3 - ctrl)) else col
            u[row, col] = 1
        return u

    def depol_pair(rho16, q1, q2):
        other = [q for q in range(4) if q not in (q1, q2)]
        perm = other + [q1, q2] + [4 + x for x in other] + [4 + q1, 4 + q2]
        tp = np.transpose(rho16.reshape([2] * 8), perm).reshape(4, 4, 4, 4)
        tr_red = np.einsum("abcb->ac", tp)
        out_p = np.einsum("ac,bd->abcd", tr_red, I4 / 4.0).reshape([2] * 8)
        return np.transpose(out_p, np.argsort(perm)).reshape(16, 16)

    uA, uB = cnot4(0, 2), cnot4(1, 3)
    states = [
        (0.76, 0.10, 0.09, 0.05),
        (0.62, 0.18, 0.12, 0.08),
        (0.50, 0.25, 0.15, 0.10),
    ]
    max_off = 0.0
    max_w_err = 0.0
    checks = 0
    for pa in states:
        for pb in states:
            r0 = np.kron(sum(x * P for x, P in zip(pa, PROJS)), sum(x * P for x, P in zip(pb, PROJS)))
            for pg in (1.0, 0.99, 0.95, 0.85, 0.50):
                rA = pg * (uA @ r0 @ uA.conj().T) + (1.0 - pg) * depol_pair(r0, 0, 2)
                rAB = pg * (uB @ rA @ uB.conj().T) + (1.0 - pg) * depol_pair(rA, 1, 3)
                good = np.zeros((4, 4), complex)
                for tgt in (0, 3):
                    idx = [keep * 4 + tgt for keep in range(4)]
                    good += rAB[np.ix_(idx, idx)]
                w_dm = tuple(float(np.trace(good @ P).real) for P in PROJS)
                recon = sum(wi * P for wi, P in zip(w_dm, PROJS))
                max_off = max(max_off, float(np.max(np.abs(good - recon))))
                w_pred = f2_noisy_bell(pa, pb, pg)
                max_w_err = max(max_w_err, max(abs(x - y) for x, y in zip(w_dm, w_pred)))
                checks += 1
    assert max_off < 1e-14 and max_w_err < 1e-14, (max_off, max_w_err)
    return {"checked_pairs_times_pg": checks, "max_off_bell_error": max_off, "max_weight_error": max_w_err}


def verify_output_vs_once_rotated_equivalence():
    """Verify exact equivalence on isotropic Werner edges between per-layer output rotation
    and once-rotated input batch at every depth n = 1..50."""
    max_diff = 0.0
    for rot in ("hadamard", "dejmps", "cyclic"):
        for b in (2, 3, 5, 6):
            p_out = (1.0, 0.0, 0.0, 0.0)
            p_once = (1.0, 0.0, 0.0, 0.0)
            w = 0.94
            for _ in range(50):
                p_out = noisy_accumulator_step(p_out, (w, w, w), b, pg=1.0, mode="output", rotation=rot)
                p_once = noisy_accumulator_step(p_once, (w, w, w), b, pg=1.0, mode="once_rotated", rotation=rot)
                # Note: p_out applies rotation AFTER layer n, whereas p_once applies it BEFORE layer n+1;
                # hence p_once at layer n equals perm_bell^{-1}(p_out) unless rotated once more!
                # Specifically, applying `rotation` to p_once yields the exact same Bell state as p_out!
                p_once_rot = perm_bell(p_once, rot)
                # And their fidelities p_0 (fixed by all three rotations!) and traces q are IDENTICAL at every layer!
                max_diff = max(max_diff, abs(p_out[0] - p_once[0]), abs(sum(p_out) - sum(p_once)),
                               max(abs(a - c) for a, c in zip(p_out, p_once_rot)))
    assert max_diff < 1e-14, max_diff
    return {"max_difference_over_50_layers": max_diff}


def scan_repeated_dejmps_werner():
    """Scan finite-depth (20,000-layer, no early break) Werner thresholds w_c(b)
    for repeated standard binary DEJMPS across b = 2..8."""
    def step_fast(p0, p1, p2, p3, w, b):
        q = p0 + p1 + p2 + p3
        if q <= 0.0:
            return 0.0, 0.0, 0.0, 0.0
        shift = 0.25 * (1.0 - w) * q
        s0 = w * p0 + shift
        s1 = w * p1 + shift
        s2 = w * p2 + shift
        s3 = w * p3 + shift
        omq = 1.0 - q
        a0 = a1 = a2 = a3 = 0.0
        e0 = 1.0
        for _ in range(b):
            n0 = omq * a0 + e0 * s0 + a0 * s0 + a3 * s3
            n1 = omq * a1 + e0 * s1 + a1 * s1 + a2 * s2
            n2 = omq * a2 + e0 * s2 + a0 * s3 + a3 * s0
            n3 = omq * a3 + e0 * s3 + a1 * s2 + a2 * s1
            a0, a1, a2, a3 = n0, n1, n2, n3
            e0 *= omq
        return a0, a1, a2, a3

    # Verify step_fast matches noisy_accumulator_step identically before scanning
    test_p = (0.52, 0.14, 0.11, 0.07)
    for b_chk in (2, 5, 8):
        p_ref = noisy_accumulator_step(test_p, (0.91, 0.91, 0.91), b_chk, pg=1.0, mode="repeated_dejmps")
        p_fst = step_fast(*test_p, 0.91, b_chk)
        assert max(abs(x - y) for x, y in zip(p_ref, p_fst)) < 1e-15

    rows = []
    for b in range(2, 9):
        lo, hi = 0.5, 1.0
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            p0, p1, p2, p3 = 1.0, 0.0, 0.0, 0.0
            for _ in range(20000):
                p0, p1, p2, p3 = step_fast(p0, p1, p2, p3, mid, b)
            q = p0 + p1 + p2 + p3
            fbar = p0 / q if q > 1e-12 else 0.25
            if fbar > 0.5:
                hi = mid
            else:
                lo = mid
        # Verify above threshold at hi + 1e-5 for 20000 steps
        w = min(1.0, hi + 1e-5)
        p = (1.0, 0.0, 0.0, 0.0)
        for _ in range(20000):
            p = noisy_accumulator_step(p, (w, w, w), b, pg=1.0, mode="repeated_dejmps")
        p2 = noisy_accumulator_step(p, (w, w, w), b, pg=1.0, mode="repeated_dejmps")
        p3 = noisy_accumulator_step(p2, (w, w, w), b, pg=1.0, mode="repeated_dejmps")
        q1, q2 = sum(p), sum(p2)
        res2 = max(abs(p3[i] - p[i]) for i in range(4))
        rows.append({
            "b": b,
            "w_c": hi,
            "F_link_c": (1 + 3 * hi) / 4,
            "F_bar_above_even": p[0] / q1,
            "F_bar_above_odd": p2[0] / q2,
            "q_above": q1,
            "two_step_res": res2,
        })
    return rows


def scan_noisy_gate_tolerance():
    """Find max tolerable CNOT gate error eps_g^max = 1 - p_g^max for w = 1.0 and w = 0.95."""
    configs = [
        ("hadamard", "output", "hadamard"),
        ("dejmps_batch", "output", "dejmps"),
        ("cyclic", "output", "cyclic"),
        ("repeated_dejmps", "repeated_dejmps", "dejmps"),
    ]
    rows = []
    for w_link in (1.0, 0.95):
        for b in (2, 3, 4, 5, 6, 7, 8):
            row = {"w_link": w_link, "b": b}
            for label, mode, rot in configs:
                lo, hi = 0.70, 1.0
                # Check if even pg=1.0 persists
                p = (1.0, 0.0, 0.0, 0.0)
                for _ in range(3000):
                    p = noisy_accumulator_step(p, (w_link, w_link, w_link), b, pg=1.0, mode=mode, rotation=rot)
                    if sum(p) <= 1e-12 or p[0] / sum(p) < 0.35:
                        break
                if sum(p) <= 1e-12 or p[0] / sum(p) <= 0.5:
                    row[f"{label}_eps_max"] = 0.0
                    continue
                for _ in range(38):
                    mid = (lo + hi) / 2
                    p = (1.0, 0.0, 0.0, 0.0)
                    for _ in range(6000):
                        p = noisy_accumulator_step(p, (w_link, w_link, w_link), b, pg=mid, mode=mode, rotation=rot)
                        if sum(p) <= 1e-12 or p[0] / sum(p) < 0.35:
                            break
                    if sum(p) > 1e-12 and p[0] / sum(p) > 0.5:
                        hi = mid
                    else:
                        lo = mid
                row[f"{label}_eps_max"] = max(0.0, 1.0 - hi)
            rows.append(row)
    return rows


def probe_hadamard_b6_resonant_window():
    """Particle-population probe of full rank-4 record-resolved states at b=6, Hadamard H x H,
    across the separable-resonance window w in {0.90, 0.91, 0.92} and above threshold w = 0.925.

    Tests whether record-resolved heralded entanglement P(A, max_j p_j > 1/2) survives inside
    the window where the conditional average state is strictly separable (F_bar ~ 0.27-0.29 < 1/2).
    """
    N = 65536
    b = 6
    max_depth = 160
    replicates = 4
    ws = [0.90, 0.91, 0.92, 0.925]
    summary_rows = []

    for w in ws:
        # Compute exact 4D reference at depth max_depth
        qr = mzr = mxr = myr = 1.0
        for _ in range(max_depth):
            qr, mzr, mxr, myr = rank4_moment_step(qr, mzr, mxr, myr, (w, w, w), b, rotation="hadamard")
        fbar_exact = average_fidelity(qr, mzr, mxr, myr)

        rep_stats = []
        for rep in range(replicates):
            rng = np.random.default_rng(20261000 + int(round(w * 1000)) * 10 + rep)
            # Represent N particles by present mask + (p0, p1, p2, p3)
            present = np.ones(N, dtype=bool)
            probs = np.zeros((N, 4), dtype=np.float64)
            probs[:, 0] = 1.0

            ent_depth_trace = {}
            for depth in range(1, max_depth + 1):
                # Draw b independent children indices (N, b)
                idx = rng.integers(0, N, size=(N, b))
                c_pres = present[idx]  # (N, b)
                c_p = probs[idx]       # (N, b, 4)

                # Apply Werner swapping (w, w, w) to each child state:
                # p' = w*p + (1-w)/4
                c_p = w * c_p + 0.25 * (1.0 - w)

                # Vectorized exact all-accept batch across the b slots:
                # Absent slots act as multiplicative identity (s0=d0=s1=d1=1).
                s0 = np.where(c_pres, c_p[:, :, 0] + c_p[:, :, 2], 1.0).prod(axis=1)
                d0 = np.where(c_pres, c_p[:, :, 0] - c_p[:, :, 2], 1.0).prod(axis=1)
                s1 = np.where(c_pres, c_p[:, :, 1] + c_p[:, :, 3], 1.0).prod(axis=1)
                d1 = np.where(c_pres, c_p[:, :, 1] - c_p[:, :, 3], 1.0).prod(axis=1)
                any_pres = c_pres.any(axis=1)

                p_acc = np.where(any_pres, s0 + s1, 0.0)
                u = rng.random(N)
                new_pres = any_pres & (u < p_acc)

                safe_p = np.where(new_pres, p_acc, 1.0)
                # Before Hadamard output permutation:
                o0 = 0.5 * (s0 + d0) / safe_p
                o1 = 0.5 * (s1 + d1) / safe_p
                o2 = 0.5 * (s0 - d0) / safe_p
                o3 = 0.5 * (s1 - d1) / safe_p
                # Apply Hadamard H x H output permutation: (p0, p2, p1, p3)
                new_probs = np.zeros((N, 4), dtype=np.float64)
                new_probs[new_pres, 0] = o0[new_pres]
                new_probs[new_pres, 1] = o2[new_pres]
                new_probs[new_pres, 2] = o1[new_pres]
                new_probs[new_pres, 3] = o3[new_pres]

                present = new_pres
                probs = new_probs

                if depth in (10, 20, 40, 80, 160):
                    q_est = float(present.mean())
                    max_p = probs.max(axis=1)
                    ent_mask = present & (max_p > 0.5 + 1e-12)
                    ent_prob = float(ent_mask.mean())
                    conc_mean = float(np.where(present, np.maximum(0.0, 2.0 * max_p - 1.0), 0.0).mean())
                    fbar_est = float(probs[present, 0].mean()) if present.any() else 0.25
                    ent_depth_trace[depth] = (q_est, fbar_est, ent_prob, conc_mean)

            rep_stats.append(ent_depth_trace)

        for depth in (10, 20, 40, 80, 160):
            qs = [r[depth][0] for r in rep_stats]
            fbs = [r[depth][1] for r in rep_stats]
            eps = [r[depth][2] for r in rep_stats]
            cms = [r[depth][3] for r in rep_stats]
            summary_rows.append({
                "w": w,
                "depth": depth,
                "q_mean": float(np.mean(qs)),
                "F_bar_mean": float(np.mean(fbs)),
                "F_bar_exact_d160": fbar_exact if depth == 160 else "",
                "heralded_ent_prob_mean": float(np.mean(eps)),
                "heralded_ent_prob_max": float(np.max(eps)),
                "heralded_conc_mean": float(np.mean(cms)),
            })
    return summary_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dm_audit = verify_noisy_cnot_density_matrix()
    eq_audit = verify_output_vs_once_rotated_equivalence()
    rep_dejmps = scan_repeated_dejmps_werner()
    gate_tol = scan_noisy_gate_tolerance()
    res_probe = probe_hadamard_b6_resonant_window()

    for name, rows in [
        ("repeated_dejmps_werner.csv", rep_dejmps),
        ("noisy_gate_tolerance.csv", gate_tol),
        ("hadamard_b6_resonant_probe.csv", res_probe),
    ]:
        with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    summary = {
        "noisy_cnot_dm_audit": dm_audit,
        "output_vs_once_rotated_equivalence": eq_audit,
        "repeated_dejmps_werner": rep_dejmps,
        "noisy_gate_tolerance": gate_tol,
        "hadamard_b6_resonant_probe": res_probe,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("1. Noisy CNOT DM audit:", dm_audit)
    print("2. Output vs once-rotated equivalence:", eq_audit)
    print("\n3. Repeated standard binary DEJMPS Werner thresholds:")
    for r in rep_dejmps:
        print(f"  b={r['b']}: w_c={r['w_c']:.6f} (F_c={r['F_link_c']:.6f}), F_above={r['F_bar_above_even']:.4f}, res2={r['two_step_res']:.2e}")
    print("\n4. Max tolerable CNOT gate error eps_g^max = 1 - p_g^max:")
    for r in gate_tol:
        print(
            f"  w={r['w_link']:.2f} b={r['b']}: had={r['hadamard_eps_max']:.5f}, "
            f"dej_batch={r['dejmps_batch_eps_max']:.5f}, cyc={r['cyclic_eps_max']:.5f}, rep_dej={r['repeated_dejmps_eps_max']:.5f}"
        )
    print("\n5. Hadamard b=6 resonant window particle probe (N=65536, 4 reps):")
    for r in res_probe:
        if r["depth"] in (40, 160):
            print(
                f"  w={r['w']:.3f} d={r['depth']:3d}: q={r['q_mean']:.4f}, F_bar={r['F_bar_mean']:.4f}, "
                f"H(F>1/2)={r['heralded_ent_prob_mean']:.6f} (max={r['heralded_ent_prob_max']:.6f}), E[C]={r['heralded_conc_mean']:.6f}"
            )


if __name__ == "__main__":
    main()
