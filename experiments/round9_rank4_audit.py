"""Independent density-operator audit and phase diagram for rank-four Bell-diagonal closure.

Verifies:
1. Direct 4-qubit (two-input) and 6-qubit (three-input) density-operator
   bilateral-CNOT purification, Bell-measurement swapping, and bilateral
   Clifford rotations (H x H, R_x(pi/2) x R_x(-pi/2), and (S H) x (S^dag H))
   against exact analytical formulas in src/bell_diagonal.py.
2. Exact rational 4D moment closure against complete distribution enumeration
   on heterogeneous rank-four input mixtures with explicit absence.
3. Exact rational quantum convexity-separation example: an averaged conditional
   output state that is strictly separable (F_bar <= 1/2, C(rho_bar) = 0) while
   the heralded entanglement tail P(A, F > 1/2) and E[C(rho) 1_A] are strictly positive.
4. High-precision Werner-state phase diagram across b = 2..8 for Hadamard (H x H),
   DEJMPS (R_x(pi/2) x R_x(-pi/2)), and cyclic ((S H) x (S^dag H)) rotations,
   plus biased-Pauli perturbation away from the rank-two limit.
"""
from __future__ import annotations

import csv
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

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

OUT = ROOT / "results" / "round9_rank4"

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S = np.diag([1, 1j]).astype(complex)
SD = S.conj().T
RX_P = (I - 1j * X) / np.sqrt(2)
RX_M = (I + 1j * X) / np.sqrt(2)

BELL_VECS = [
    np.array([1, 0, 0, 1], complex) / np.sqrt(2),   # Phi+ (00)
    np.array([0, 1, 1, 0], complex) / np.sqrt(2),   # Psi+ (01)
    np.array([1, 0, 0, -1], complex) / np.sqrt(2),  # Phi- (10)
    np.array([0, 1, -1, 0], complex) / np.sqrt(2),  # Psi- (11)
]
BELL_PROJS = [np.outer(v, v.conj()) for v in BELL_VECS]

ROTATION_UNITARIES = {
    "none": np.kron(I, I),
    "hadamard": np.kron(H, H),
    "dejmps": np.kron(RX_P, RX_M),
    "cyclic": np.kron(S @ H, SD @ H),
}

ZZ = np.kron(Z, Z)
XX = np.kron(X, X)
MYY = -np.kron(Y, Y)

ERRORS: dict[str, float] = {}
COUNTS: dict[str, int] = {}


def check(label: str, actual, expected, tol: float = 3e-12) -> None:
    err = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    ERRORS[label] = max(ERRORS.get(label, 0.0), err)
    COUNTS[label] = COUNTS.get(label, 0) + 1
    if err > tol:
        raise AssertionError((label, err, actual, expected))


def bell_density(probs) -> np.ndarray:
    return sum(float(p) * proj for p, proj in zip(probs, BELL_PROJS))


def cnot(n: int, control: int, target: int) -> np.ndarray:
    u = np.zeros((2**n, 2**n), complex)
    for col in range(2**n):
        row = col ^ (1 << (n - 1 - target)) if col & (1 << (n - 1 - control)) else col
        u[row, col] = 1
    return u


def purify_two_dm(rho_a: np.ndarray, rho_b: np.ndarray, rotation: str = "none"):
    u = cnot(4, 0, 2) @ cnot(4, 1, 3)
    r = u @ np.kron(rho_a, rho_b) @ u.conj().T
    good = np.zeros((4, 4), complex)
    total = 0j
    for target in range(4):
        idx = [keep * 4 + target for keep in range(4)]
        branch = r[np.ix_(idx, idx)]
        total += np.trace(branch)
        if target in (0, 3):
            good += branch
    check("two_input_completeness", total, 1.0)
    u_rot = ROTATION_UNITARIES[rotation]
    good = u_rot @ good @ u_rot.conj().T
    p = float(np.trace(good).real)
    return p, good / p


def purify_three_dm(rho_a: np.ndarray, rho_b: np.ndarray, rho_c: np.ndarray, rotation: str = "none"):
    r = np.kron(np.kron(rho_a, rho_b), rho_c)
    u = np.eye(64, dtype=complex)
    for ctrl, tgt in [(0, 2), (1, 3), (0, 4), (1, 5)]:
        u = cnot(6, ctrl, tgt) @ u
    r = u @ r @ u.conj().T
    good = np.zeros((4, 4), complex)
    total = 0j
    for target in range(16):
        idx = [keep * 16 + target for keep in range(4)]
        branch = r[np.ix_(idx, idx)]
        total += np.trace(branch)
        bits = [(target >> sh) & 1 for sh in (3, 2, 1, 0)]
        if bits[0] == bits[1] and bits[2] == bits[3]:
            good += branch
    check("three_input_completeness", total, 1.0)
    u_rot = ROTATION_UNITARIES[rotation]
    good = u_rot @ good @ u_rot.conj().T
    p = float(np.trace(good).real)
    return p, good / p


def swap_dm(rho_a: np.ndarray, rho_b: np.ndarray):
    r = np.kron(rho_a, rho_b)
    corrections = [I, X, Z, X @ Z]
    outputs = []
    for vec, corr in zip(BELL_VECS, corrections):
        k = np.zeros((4, 16), complex)
        for a, r1, r2, b in product(range(2), repeat=4):
            k[2 * a + b, 8 * a + 4 * r1 + 2 * r2 + b] = vec[2 * r1 + r2].conj()
        out = k @ r @ k.conj().T
        p = float(np.trace(out).real)
        feed = np.kron(I, corr)
        outputs.append((p, feed @ out @ feed.conj().T / p))
    check("swap_completeness", sum(p for p, _ in outputs), 1.0)
    return outputs


def wootters_concurrence(rho: np.ndarray) -> float:
    vals, vecs = np.linalg.eigh((rho + rho.conj().T) / 2)
    root = (vecs * np.sqrt(np.maximum(vals, 0))) @ vecs.conj().T
    yy = np.kron(Y, Y)
    mat = root @ yy @ rho.conj() @ yy @ root
    evals = np.sqrt(np.maximum(np.linalg.eigvalsh((mat + mat.conj().T) / 2), 0))
    return max(0.0, float(evals[-1] - evals[:-1].sum()))


def audit_quantum_channels():
    # Diverse rank-4 Bell-diagonal test states (Werner, biased Pauli, asymmetric).
    test_states = [
        (0.82, 0.08, 0.06, 0.04),
        (0.65, 0.20, 0.10, 0.05),
        (0.55, 0.15, 0.15, 0.15),
        (0.45, 0.30, 0.15, 0.10),
        (0.70, 0.05, 0.20, 0.05),
    ]
    for a, b in product(test_states, repeat=2):
        rho_a, rho_b = bell_density(a), bell_density(b)
        for rot in ("none", "hadamard", "dejmps", "cyclic"):
            p_dm, out_dm = purify_two_dm(rho_a, rho_b, rotation=rot)
            p_th, out_th = purify_bell_diagonal((a, b), rotation=rot)
            check(f"two_input_prob_{rot}", p_dm, p_th)
            check(f"two_input_dm_{rot}", out_dm, bell_density(out_th))
            check(f"two_input_concurrence_{rot}", wootters_concurrence(out_dm), bell_concurrence(out_th), tol=5e-8)
        # Verify swapping preserves Bell-diagonal family and multiplies Pauli expectations.
        ea = pauli_from_bell(a)
        eb = pauli_from_bell(b)
        swapped_expected = bell_density(bell_from_pauli(ea[0] * eb[0], ea[1] * eb[1], ea[2] * eb[2]))
        for p_sw, rho_sw in swap_dm(rho_a, rho_b):
            check("rank4_swap_prob", p_sw, 0.25)
            check("rank4_swap_dm", rho_sw, swapped_expected)

    # Direct 6-qubit three-input checks on 27 rank-4 triples across all rotations.
    triples = test_states[:3]
    for a, b, c in product(triples, repeat=3):
        rho_a, rho_b, rho_c = bell_density(a), bell_density(b), bell_density(c)
        for rot in ("none", "hadamard", "dejmps", "cyclic"):
            p_dm, out_dm = purify_three_dm(rho_a, rho_b, rho_c, rotation=rot)
            p_th, out_th = purify_bell_diagonal((a, b, c), rotation=rot)
            check(f"three_input_prob_{rot}", p_dm, p_th)
            check(f"three_input_dm_{rot}", out_dm, bell_density(out_th))

    # Direct density-operator mixture test with absence and nonidentical children.
    dist_a = [
        (0.25, None),
        (0.35, (0.75, 0.10, 0.10, 0.05)),
        (0.40, (0.50, 0.25, 0.15, 0.10)),
    ]
    dist_b = [
        (0.20, None),
        (0.50, (0.80, 0.05, 0.10, 0.05)),
        (0.30, (0.40, 0.30, 0.20, 0.10)),
    ]
    dist_c = [
        (0.30, None),
        (0.70, (0.65, 0.15, 0.12, 0.08)),
    ]
    for rot in ("none", "hadamard", "dejmps", "cyclic"):
        avg_out = np.zeros((4, 4), complex)
        for (wa, sa), (wb, sb), (wc, sc) in product(dist_a, dist_b, dist_c):
            w = wa * wb * wc
            pres = [s for s in (sa, sb, sc) if s is not None]
            if not pres:
                continue
            if len(pres) == 1:
                u_rot = ROTATION_UNITARIES[rot]
                avg_out += w * (u_rot @ bell_density(pres[0]) @ u_rot.conj().T)
            elif len(pres) == 2:
                p, rho = purify_two_dm(bell_density(pres[0]), bell_density(pres[1]), rotation=rot)
                avg_out += w * p * rho
            else:
                p, rho = purify_three_dm(bell_density(pres[0]), bell_density(pres[1]), bell_density(pres[2]), rotation=rot)
                avg_out += w * p * rho
        q_dm = float(np.trace(avg_out).real)
        mz_dm = float(np.trace(avg_out @ ZZ).real)
        mx_dm = float(np.trace(avg_out @ XX).real)
        my_dm = float(np.trace(avg_out @ MYY).real)

        child_moms = []
        for d in (dist_a, dist_b, dist_c):
            q = mz = mx = my = 0.0
            for w, s in d:
                if s is not None:
                    cz, cx, cy = pauli_from_bell(s)
                    q += w
                    mz += w * cz
                    mx += w * cx
                    my += w * cy
            child_moms.append((q, mz, mx, my))
        pred = rank4_noniid_moment_step(child_moms, [(1.0, 1.0, 1.0)] * 3, rotation=rot)
        check(f"three_child_mixture_4d_{rot}", (q_dm, mz_dm, mx_dm, my_dm), pred)


def audit_exact_rational_closure_and_convexity():
    # 1. Exact rational non-i.i.d. distribution enumeration vs closed 4D formula.
    d1 = {
        None: Fraction(1, 5),
        (Fraction(7, 10), Fraction(1, 10), Fraction(1, 10), Fraction(1, 10)): Fraction(1, 2),
        (Fraction(1, 2), Fraction(1, 4), Fraction(3, 20), Fraction(1, 10)): Fraction(3, 10),
    }
    d2 = {
        None: Fraction(1, 4),
        (Fraction(4, 5), Fraction(1, 20), Fraction(1, 10), Fraction(1, 20)): Fraction(3, 4),
    }
    d3 = {
        None: Fraction(1, 3),
        (Fraction(3, 5), Fraction(1, 5), Fraction(1, 10), Fraction(1, 10)): Fraction(2, 3),
    }
    edge = (Fraction(9, 10), Fraction(4, 5), Fraction(7, 10))
    for rot in ("none", "hadamard", "dejmps", "cyclic"):
        out_dist = rank4_distribution_step((d1, d2, d3), edge, rotation=rot)
        m_exact = rank4_distribution_moments(out_dist)
        m_closed = rank4_noniid_moment_step(
            [rank4_distribution_moments(d) for d in (d1, d2, d3)],
            [edge] * 3,
            rotation=rot,
        )
        assert m_exact == m_closed, (rot, m_exact, m_closed)

    # 2. Exact rational quantum convexity-separation example (two-input module, c=(1,1,1)):
    # Each input is present (q=1) and equals either:
    #   rho_A (prob 1/2): Werner-like entangled state (4/5, 1/15, 1/15, 1/15) -> F = 4/5
    #   rho_B (prob 1/2): separable/noisy state       (1/5, 1/5, 3/10, 3/10) -> F = 1/5
    # Let's craft a clean symmetric example where output conditional average state has F_bar < 1/2
    # (strictly separable average state!), while the heralded entangled output (rho_A, rho_A)
    # has high fidelity F > 1/2 and positive probability!
    rho_hi = (Fraction(4, 5), Fraction(1, 15), Fraction(1, 15), Fraction(1, 15))
    rho_lo = (Fraction(1, 4), Fraction(1, 4), Fraction(1, 4), Fraction(1, 4))  # maximally mixed
    # Mix with prob 1/3 hi and 2/3 lo, perfect edges (1,1,1), 2 inputs:
    d_sep = {rho_hi: Fraction(1, 3), rho_lo: Fraction(2, 3)}
    out_sep = rank4_distribution_step((d_sep, d_sep), (Fraction(1), Fraction(1), Fraction(1)), rotation="none")
    q_s, mz_s, mx_s, my_s = rank4_distribution_moments(out_sep)
    m_closed_sep = rank4_moment_step(*rank4_distribution_moments(d_sep), (Fraction(1), Fraction(1), Fraction(1)), 2, rotation="none")
    assert (q_s, mz_s, mx_s, my_s) == m_closed_sep
    avg_bell = bell_from_pauli(mz_s / q_s, mx_s / q_s, my_s / q_s)
    f_bar = avg_bell[0]
    c_bar = bell_concurrence(avg_bell)
    # Heralded entanglement tail and unconditional mean concurrence:
    heralded_ent_prob = sum((w for st, w in out_sep.items() if st is not None and max(st) > Fraction(1, 2)), Fraction(0))
    heralded_mean_conc = sum((w * bell_concurrence(st) for st, w in out_sep.items() if st is not None), Fraction(0))
    assert f_bar < Fraction(1, 2) and c_bar == 0, (f_bar, c_bar)
    assert heralded_ent_prob > 0 and heralded_mean_conc > 0

    # Also evaluate multi-depth Werner state where average state becomes separable
    # at intermediate depth vs heralded entangled fraction via exact depth-2 enumeration!
    return {
        "input_distribution": {
            "rho_hi": [str(x) for x in rho_hi],
            "p_hi": "1/3",
            "rho_lo": [str(x) for x in rho_lo],
            "p_lo": "2/3",
        },
        "output_moments_exact": {
            "q": str(q_s),
            "m_Z": str(mz_s),
            "m_X": str(mx_s),
            "m_Y": str(my_s),
        },
        "average_conditional_bell_probs": [str(x) for x in avg_bell],
        "average_conditional_fidelity": str(f_bar),
        "average_conditional_fidelity_float": float(f_bar),
        "average_state_concurrence": str(c_bar),
        "heralded_entangled_probability": str(heralded_ent_prob),
        "heralded_entangled_probability_float": float(heralded_ent_prob),
        "heralded_mean_concurrence": str(heralded_mean_conc),
        "heralded_mean_concurrence_float": float(heralded_mean_conc),
        "output_support": [
            {
                "bell_probs": [str(x) for x in st],
                "fidelity": str(st[0]),
                "concurrence": str(bell_concurrence(st)),
                "probability": str(w),
            }
            for st, w in sorted(out_sep.items(), key=lambda kv: (-1 if kv[0] is None else kv[0][0]), reverse=True)
            if st is not None
        ],
    }


def scan_werner_phase_diagram():
    """Scan Werner-state average-fidelity thresholds across b = 2..8 and rotations
    using 20,000 exact layers without early stopping."""
    rows = []
    bs = np.arange(2, 9)
    for rot in ("hadamard", "dejmps", "cyclic"):
        # Vectorized bisection across all b = 2..8 simultaneously at full 20,000 layers (no early break)
        lo = np.full(len(bs), 0.5, dtype=np.float64)
        hi = np.full(len(bs), 1.0, dtype=np.float64)
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            q = np.ones(len(bs), dtype=np.float64)
            mz = np.ones(len(bs), dtype=np.float64)
            mx = np.ones(len(bs), dtype=np.float64)
            my = np.ones(len(bs), dtype=np.float64)
            for _ in range(20000):
                q, mz, mx, my = rank4_moment_step(q, mz, mx, my, (mid, mid, mid), bs, rotation=rot)
            fbar = np.where(q > 1e-12, average_fidelity(q, mz, mx, my), 0.25)
            hi = np.where(fbar > 0.5, mid, hi)
            lo = np.where(fbar > 0.5, lo, mid)

        def eval_vec(w_arr):
            q = np.ones(len(bs), dtype=np.float64)
            mz = np.ones(len(bs), dtype=np.float64)
            mx = np.ones(len(bs), dtype=np.float64)
            my = np.ones(len(bs), dtype=np.float64)
            for _ in range(20000):
                q, mz, mx, my = rank4_moment_step(q, mz, mx, my, (w_arr, w_arr, w_arr), bs, rotation=rot)
            q2, mz2, mx2, my2 = rank4_moment_step(q, mz, mx, my, (w_arr, w_arr, w_arr), bs, rotation=rot)
            q3, mz3, mx3, my3 = rank4_moment_step(q2, mz2, mx2, my2, (w_arr, w_arr, w_arr), bs, rotation=rot)
            f1 = np.where(q > 1e-12, average_fidelity(q, mz, mx, my), 0.25)
            f2 = np.where(q2 > 1e-12, average_fidelity(q2, mz2, mx2, my2), 0.25)
            res2 = np.maximum.reduce([np.abs(q3 - q), np.abs(mz3 - mz), np.abs(mx3 - mx), np.abs(my3 - my)])
            return q, f1, q2, f2, res2

        w_above = np.minimum(1.0, hi + 1e-5)
        w_below = np.maximum(0.0, lo - 1e-5)
        qa, fa1, _, fa2, res2 = eval_vec(w_above)
        _, fb1, _, _, _ = eval_vec(w_below)
        for i, b_val in enumerate(bs):
            rows.append({
                "rotation": rot,
                "b": int(b_val),
                "w_c": float(hi[i]),
                "F_link_c": float((1.0 + 3.0 * hi[i]) / 4.0),
                "F_bar_just_below": float(fb1[i]),
                "F_bar_just_above_even": float(fa1[i]),
                "F_bar_just_above_odd": float(fa2[i]),
                "q_just_above_even": float(qa[i]),
                "two_step_residual_above": float(res2[i]),
            })

    # Compute full F_bar(w) curves for b=3, 5, 6 (hadamard, dejmps, cyclic) WITHOUT early breaking:
    # run 10,000 exact layers from (1, 1, 1, 1), then average over a 64-layer tail window
    # (depths 10,001..10,064) while also recording the terminal even/odd values.
    ws = np.linspace(0.86, 0.99, 261)
    curve_data: dict[str, np.ndarray] = {"w": ws, "F_link": (1.0 + 3.0 * ws) / 4.0}
    for rot in ("hadamard", "dejmps", "cyclic"):
        for b in (3, 5, 6):
            q = np.ones_like(ws)
            mz = np.ones_like(ws)
            mx = np.ones_like(ws)
            my = np.ones_like(ws)
            for _ in range(10000):
                q, mz, mx, my = rank4_moment_step(q, mz, mx, my, (ws, ws, ws), b, rotation=rot)
            curve_data[f"{rot}_b{b}_even"] = average_fidelity(q, mz, mx, my)
            tail_sum = np.zeros_like(ws)
            for step_i in range(64):
                q, mz, mx, my = rank4_moment_step(q, mz, mx, my, (ws, ws, ws), b, rotation=rot)
                f_cur = average_fidelity(q, mz, mx, my)
                if step_i == 0:
                    curve_data[f"{rot}_b{b}_odd"] = f_cur
                tail_sum += f_cur
            curve_data[f"{rot}_b{b}_tail64_avg"] = tail_sum / 64.0

    curve_rows = []
    for i in range(len(ws)):
        curve_rows.append({k: float(v[i]) for k, v in curve_data.items()})

    # Biased Pauli noise perturbation away from rank-2 (p_Z = eps_Z):
    # Link Bell probs: (1-eps_Z)*(1+c)/2, (1-eps_Z)*(1-c)/2, eps_Z*(1+c)/2, eps_Z*(1-c)/2
    # -> e_Z = c, e_X = 1 - 2*eps_Z, e_Y = c*(1 - 2*eps_Z).
    biased_rows = []
    for eps_z in [0.0, 1e-4, 1e-3, 5e-3, 1e-2, 2e-2, 3e-2, 5e-2]:
        row = {"eps_Z": eps_z}
        for rot in ("hadamard", "cyclic"):
            for b in (3, 5, 6):
                lo, hi = 0.45, 1.0
                for _ in range(40):
                    mid = (lo + hi) / 2
                    edge = (mid, 1 - 2 * eps_z, mid * (1 - 2 * eps_z))
                    q = mz = mx = my = 1.0
                    for _ in range(6000):
                        q, mz, mx, my = rank4_moment_step(q, mz, mx, my, edge, b, rotation=rot)
                        if average_fidelity(q, mz, mx, my) < 0.30:
                            break
                    fbar = average_fidelity(q, mz, mx, my) if q > 1e-12 else 0.25
                    if fbar > 0.5:
                        hi = mid
                    else:
                        lo = mid
                row[f"{rot}_b{b}"] = hi
        biased_rows.append(row)

    return rows, curve_rows, biased_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    audit_quantum_channels()
    convexity = audit_exact_rational_closure_and_convexity()
    werner_rows, curve_rows, biased_rows = scan_werner_phase_diagram()

    for filename, rows in [
        ("werner_thresholds.csv", werner_rows),
        ("werner_curves.csv", curve_rows),
        ("biased_pauli_thresholds.csv", biased_rows),
    ]:
        with (OUT / filename).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    report = {
        "assertion_count": sum(COUNTS.values()),
        "max_errors": {k: {"count": COUNTS[k], "max_error": ERRORS[k]} for k in sorted(COUNTS)},
        "all_passed": True,
        "convexity_separation_example": convexity,
        "werner_thresholds": werner_rows,
        "biased_pauli_thresholds": biased_rows,
    }
    (OUT / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Density-operator & rational audit passed: {report['assertion_count']} assertions.")
    print("Convexity separation:", json.dumps(convexity, indent=2))
    print("\nWerner thresholds:")
    for r in werner_rows:
        print(
            f"  {r['rotation']:8s} b={r['b']}: w_c={r['w_c']:.6f} (F_c={r['F_link_c']:.6f}), "
            f"F_bar_below={r['F_bar_just_below']:.4f}, F_bar_above=({r['F_bar_just_above_even']:.4f}, {r['F_bar_just_above_odd']:.4f})"
        )


if __name__ == "__main__":
    main()
