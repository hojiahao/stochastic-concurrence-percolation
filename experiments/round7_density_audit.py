"""Independent density-operator check of the declared rank-two instruments.

No classical hidden-label update is used to generate the quantum outputs.
The checked formulas are Wang et al., SI S14--S18, not new results.
Run with Python/numpy; writes only its own versioned audit directory.
"""
from itertools import product
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "round7_density_audit"
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
BELL = [np.array(v, complex) / np.sqrt(2) for v in
        ([1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 0, -1], [0, 1, -1, 0])]
PHI = np.outer(BELL[0], BELL[0].conj())
PSI = np.outer(BELL[1], BELL[1].conj())
ERRORS = {}
COUNTS = {}


def check(label, actual, expected, tol=3e-12):
    err = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
    ERRORS[label] = max(ERRORS.get(label, 0.0), err)
    COUNTS[label] = COUNTS.get(label, 0) + 1
    if err > tol:
        raise AssertionError((label, err, actual, expected))


def state(c):
    return (1 + c) / 2 * PHI + (1 - c) / 2 * PSI


def verify_density(rho):
    check("hermiticity", rho, rho.conj().T)
    check("normalized_trace", np.trace(rho), 1)
    check("positive_semidefinite", min(float(np.linalg.eigvalsh(rho).min()), 0), 0)


def cnot(n, control, target):
    u = np.zeros((2**n, 2**n), complex)
    for col in range(2**n):
        row = col ^ (1 << (n - 1 - target)) if col & (1 << (n - 1 - control)) else col
        u[row, col] = 1
    return u


def purify_instrument(a, b):
    # Order A1 B1 A2 B2; the two spatially local CNOT gates act on both sides.
    u = cnot(4, 0, 2) @ cnot(4, 1, 3)
    r = u @ np.kron(a, b) @ u.conj().T
    branches = []
    for target in range(4):
        k = np.zeros((4, 16), complex)
        for keep in range(4):
            k[keep, keep * 4 + target] = 1
        branches.append(k @ r @ k.conj().T)
    check("purification_branch_completeness", sum(np.trace(s) for s in branches), 1)
    success = branches[0] + branches[3]  # Accept target results 00 and 11.
    p = float(np.trace(success).real)
    return p, success / p, branches


def swap_instrument(a, b):
    # Order A R1 R2 B. Explicit Bell measurement on R1 R2, then feed-forward.
    r = np.kron(a, b)
    result = []
    corrections = [I, X, Z, X @ Z]
    for bell, corr in zip(BELL, corrections):
        k = np.zeros((4, 16), complex)
        for abit, r1, r2, bbit in product(range(2), repeat=4):
            k[2 * abit + bbit, 8 * abit + 4 * r1 + 2 * r2 + bbit] = bell[2 * r1 + r2].conj()
        out = k @ r @ k.conj().T
        p = float(np.trace(out).real)
        feed = np.kron(I, corr)
        result.append((p, feed @ out @ feed.conj().T / p))
    check("swapping_branch_completeness", sum(p for p, _ in result), 1)
    return result


def concurrence(rho):
    # Wootters formula, computed through a Hermitian square-root sandwich.
    vals, vecs = np.linalg.eigh(rho)
    root = (vecs * np.sqrt(np.maximum(vals, 0))) @ vecs.conj().T
    yy = np.kron(Y, Y)
    matrix = root @ yy @ rho.conj() @ yy @ root
    values = np.sqrt(np.maximum(np.linalg.eigvalsh((matrix + matrix.conj().T) / 2), 0))
    return max(0.0, float(values[-1] - values[:-1].sum()))


def direct_three_input(cs):
    # A1 B1 A2 B2 A3 B3. All accepted target records retained and summed.
    r = np.kron(np.kron(state(cs[0]), state(cs[1])), state(cs[2]))
    u = np.eye(64, dtype=complex)
    for control, target in [(0, 2), (1, 3), (0, 4), (1, 5)]:
        u = cnot(6, control, target) @ u
    r = u @ r @ u.conj().T
    good = np.zeros((4, 4), complex)
    total = 0j
    for target in range(16):
        indices = [keep * 16 + target for keep in range(4)]
        branch = r[np.ix_(indices, indices)]
        total += np.trace(branch)
        bits = [(target >> shift) & 1 for shift in [3, 2, 1, 0]]
        if bits[0] == bits[1] and bits[2] == bits[3]:
            good += branch
    check("three_input_branch_completeness", total, 1)
    p = float(np.trace(good).real)
    return p, good / p


def main():
    grid = [0.0, 0.1, 0.25, 0.5, 0.6, 0.75, 1.0]
    for ca, cb in product(grid, repeat=2):
        a, b = state(ca), state(cb)
        verify_density(a)
        p, out, branches = purify_instrument(a, b)
        pred_p = (1 + ca * cb) / 2
        pred_c = (ca + cb) / (1 + ca * cb)
        check("S18_success_probability", p, pred_p)
        check("S15_S17_density_operator", out, state(pred_c))
        verify_density(out)
        for branch in [branches[0], branches[3]]:
            check("accepted_records_same_state", branch / np.trace(branch), out)
        # Independent concurrence may be sensitive at exact rank deficiency.
        check("wootters_concurrence", concurrence(out), pred_c, tol=4e-8)
        for probability, swapped in swap_instrument(a, b):
            check("bell_outcome_probability", probability, 1 / 4)
            check("S14_swapped_density_operator", swapped, state(ca * cb))
            verify_density(swapped)

    for cs in product([0.0, 0.25, 0.6, 1.0], repeat=3):
        p, out = direct_three_input(cs)
        plus = np.prod([1 + c for c in cs])
        minus = np.prod([1 - c for c in cs])
        check("three_input_all_success_probability", p, (plus + minus) / 8)
        check("three_input_density_operator", out, state((plus - minus) / (plus + minus)))
        p12, rho12, _ = purify_instrument(state(cs[0]), state(cs[1]))
        p3, seq, _ = purify_instrument(rho12, state(cs[2]))
        check("three_input_sequential_probability", p12 * p3, p)
        check("three_input_sequential_density", seq, out)

    # One unequal-quality mixture with explicit absence on both input slots.
    # This is an averaged output substate, not a surrogate full-record tail law.
    qa, qb = 0.4, 0.7
    spectrum_a = [(0.3, 0.0), (0.7, 0.8)]
    spectrum_b = [(0.6, 0.2), (0.4, 1.0)]
    output = qa * (1 - qb) * sum(w * state(c) for w, c in spectrum_a)
    output += (1 - qa) * qb * sum(w * state(c) for w, c in spectrum_b)
    for wa, ca in spectrum_a:
        for wb, cb in spectrum_b:
            p, rho, _ = purify_instrument(state(ca), state(cb))
            output += qa * qb * wa * wb * p * rho
    q = float(np.trace(output).real)
    m = float(np.trace(output @ (PHI - PSI)).real)
    ma = qa * sum(w * c for w, c in spectrum_a)
    mb = qb * sum(w * c for w, c in spectrum_b)
    pred_q = qa * (1 - qb) + qb * (1 - qa) + (qa * qb + ma * mb) / 2
    pred_m = ma * (1 - qb) + mb * (1 - qa) + (ma * qb + mb * qa) / 2
    check("unequal_spectra_presence", q, pred_q)
    check("unequal_spectra_unconditional_quality", m, pred_m)
    verify_density(output / q)

    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "physical_model": "rank-two Phi+/Psi+; bilateral CNOT; Bell measurement with Pauli feed-forward",
        "pair_grid_cases": len(grid)**2,
        "direct_six_qubit_cases": 4**3,
        "assertion_count": sum(COUNTS.values()),
        "checks": {k: {"count": COUNTS[k], "max_absolute_error": ERRORS[k]} for k in sorted(COUNTS)},
        "all_passed": True,
        "scope": ["verifies SI S14-S18 on tested cases, not all original results",
                  "three-input check is all-success, no refill or retry",
                  "absence mixture verifies moments, not the quality-tail distribution",
                  "standard instruments are not claimed as novel"]
    }
    (OUT / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
