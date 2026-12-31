"""Independent matrix, exact enumeration, and symbolic checks of rank-four closure.

Run: python -X utf8 experiments/verify_bell_diagonal_closure.py
Only results/quantum_upgrade_rank4/audit.json is written.  The density-matrix
stage is deliberately first and builds the quantum instruments explicitly.
No output is obtained from the pre-existing rank-two density-audit script.
"""

from fractions import Fraction as F
from itertools import combinations, product
import json
from pathlib import Path
import sys

import numpy as np
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bell_diagonal_tree import (
    BELL_ORDER, CORRELATOR_ORDER, bell_mean_step, bilateral_cnot_accept,
    concurrence_of_normalized_bell_state, correlators_to_probabilities,
    dejmps_binary_unnormalized, mean_map_iid, mean_map_independent,
    opposite_x_quarter_turn_probs, probabilities_to_correlators,
    purify_available_unnormalized, rotated_batch_unnormalized,
    sequential_dejmps_mean_map, sequential_dejmps_unnormalized,
    swap_probabilities, weighted_concurrence_of_mean_substate,
)
from stochastic_tree import moment_step

OUT = ROOT / "results" / "quantum_upgrade_rank4"
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.diag([1, -1]).astype(complex)
BELL = tuple(np.array(v, complex) / np.sqrt(2) for v in
             ([1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 0, -1], [0, 1, -1, 0]))
PROJECTORS = tuple(np.outer(v, v.conj()) for v in BELL)
PAIR_ROTATION = np.kron((I - 1j * X) / np.sqrt(2),
                        (I + 1j * X) / np.sqrt(2))
COUNTS, ERRORS = {}, {}
EXACT_COUNTS = {}


def check(label, actual, expected, tol=4e-12):
    err = float(np.max(np.abs(np.asarray(actual, complex) -
                              np.asarray(expected, complex))))
    COUNTS[label] = COUNTS.get(label, 0) + 1
    ERRORS[label] = max(ERRORS.get(label, 0.0), err)
    if err > tol:
        raise AssertionError((label, err, actual, expected))


def exact(label, actual, expected):
    EXACT_COUNTS[label] = EXACT_COUNTS.get(label, 0) + 1
    if actual != expected:
        raise AssertionError((label, actual, expected))


def density(p):
    return sum(float(w) * v for w, v in zip(p, PROJECTORS))


def kron_all(items):
    out = np.array([[1.0 + 0j]])
    for item in items:
        out = np.kron(out, item)
    return out


def cnot(n, control, target):
    matrix = np.zeros((2**n, 2**n), complex)
    for col in range(2**n):
        row = col ^ (1 << (n - 1 - target)) if col & (1 << (n - 1 - control)) else col
        matrix[row, col] = 1
    return matrix


def matrix_batch(inputs, convention="ordinary"):
    """Explicit 2k-qubit circuit, all computational measurement records.

    No Bell-label acceptance formula is used here.  Accepted targets are
    00/11 at every pairwise step.  Rejected branches never count as output.
    """
    k = len(inputs)
    if not k:
        return np.zeros((4, 4), complex), []
    rho = kron_all(inputs)
    n = 2 * k
    unitary = np.eye(2**n, dtype=complex)
    if convention == "rotated_batch":
        unitary = kron_all([PAIR_ROTATION] * k)
    for j in range(1, k):
        if convention == "sequential_dejmps":
            rotation = kron_all([PAIR_ROTATION if t in (0, j) else np.eye(4)
                                 for t in range(k)])
            unitary = rotation @ unitary
        unitary = cnot(n, 1, 2 * j + 1) @ cnot(n, 0, 2 * j) @ unitary
    transformed = unitary @ rho @ unitary.conj().T
    stride = 4 ** (k - 1)
    branches = []
    accepted = np.zeros((4, 4), complex)
    for targets in product(range(4), repeat=k - 1):
        index = sum(t * 4 ** (k - 2 - j) for j, t in enumerate(targets))
        keep = [state * stride + index for state in range(4)]
        branch = transformed[np.ix_(keep, keep)]
        good = all(t in (0, 3) for t in targets)
        branches.append((targets, good, branch))
        if good:
            accepted += branch
    check("matrix_instrument_trace_completeness", sum(np.trace(x[2]) for x in branches),
          np.prod([np.trace(x) for x in inputs]))
    return accepted, branches


def matrix_swap(a, b):
    """A,R1,R2,B; explicit Bell projection on R1R2 and Pauli on B."""
    incoming = np.kron(a, b)
    outputs = []
    for ket, correction in zip(BELL, (I, X, Z, X @ Z)):
        kraus = np.zeros((4, 16), complex)
        for av, r1, r2, bv in product(range(2), repeat=4):
            kraus[2 * av + bv, 8 * av + 4 * r1 + 2 * r2 + bv] = ket[2 * r1 + r2].conj()
        branch = kraus @ incoming @ kraus.conj().T
        feed = np.kron(I, correction)
        outputs.append(feed @ branch @ feed.conj().T)
    check("matrix_swap_trace_completeness", sum(np.trace(x) for x in outputs),
          np.trace(a) * np.trace(b))
    return outputs


def matrix_absence_ensemble(ensembles, convention="ordinary"):
    output = np.zeros((4, 4), complex)
    for event in product(*ensembles):
        weight = np.prod([float(w) for w, _ in event])
        states = [density(p) for _, p in event if p is not None]
        accepted, _ = matrix_batch(states, convention)
        output += weight * accepted
    return output


def ensemble_mean(ensemble):
    weights = tuple(sum((w * p[j] for w, p in ensemble if p is not None), F(0))
                    for j in range(4))
    return probabilities_to_correlators(weights)


def density_matrix_checks():
    """Run before every label/symbolic derivation check."""
    fullrank = [tuple(map(F, s)) for s in
                [(".6", ".1", ".2", ".1"), (".55", ".05", ".1", ".3"),
                 (".45", ".15", ".25", ".15"), (".25", ".25", ".25", ".25")]]
    pure = [tuple(F(int(i == j)) for j in range(4)) for i in range(4)]
    for p in pure + fullrank:
        rho = density(p)
        check("axis_ZZ", np.trace(rho @ np.kron(Z, Z)), probabilities_to_correlators(p)[1])
        check("axis_XX", np.trace(rho @ np.kron(X, X)), probabilities_to_correlators(p)[2])
        check("axis_minus_YY", -np.trace(rho @ np.kron(Y, Y)), probabilities_to_correlators(p)[3])
        check("opposite_X_rotations", PAIR_ROTATION @ rho @ PAIR_ROTATION.conj().T,
              density(opposite_x_quarter_turn_probs(p)))
        actual, _ = matrix_batch([rho])
        check("b1_singleton_unchanged", actual, rho)
    for a, b in product(pure + fullrank, repeat=2):
        actual, records = matrix_batch([density(a), density(b)])
        prediction = bilateral_cnot_accept(a, b)
        check("b2_full_matrix_vs_BCNOT", actual, density(prediction))
        if sum(prediction) > 0:
            for _, good, record in records:
                if good:
                    check("b2_same_accepted_record_state", record, actual / 2)
        actual_d, _ = matrix_batch([density(a), density(b)], "sequential_dejmps")
        check("b2_full_matrix_vs_DEJMPS", actual_d, density(dejmps_binary_unnormalized(a, b)))
        swapped = swap_probabilities(a, b)
        for branch in matrix_swap(density(a), density(b)):
            check("corrected_swap_each_Bell_record", branch, density(swapped) / 4)
        ma, mb = probabilities_to_correlators(a), probabilities_to_correlators(b)
        check("corrected_swap_character_product", probabilities_to_correlators(swapped),
              tuple(x * y for x, y in zip(ma, mb)))
    triples = list(product(pure, repeat=3)) + list(product(fullrank[:3], repeat=3))
    for inputs in triples:
        actual, _ = matrix_batch([density(p) for p in inputs])
        check("b3_full_six_qubit_matrix", actual, density(purify_available_unnormalized(inputs)))
    for inputs in product(fullrank[:2], repeat=3):
        for convention, function in [("sequential_dejmps", sequential_dejmps_unnormalized),
                                     ("rotated_batch", rotated_batch_unnormalized)]:
            actual, _ = matrix_batch([density(p) for p in inputs], convention)
            check("b3_" + convention + "_full_matrix", actual, density(function(inputs)))
    ensembles = [
        [(F(1, 4), None), (F(1, 4), fullrank[0]), (F(1, 2), fullrank[1])],
        [(F(1, 3), None), (F(1, 2), fullrank[2]), (F(1, 6), fullrank[0])],
        [(F(2, 5), None), (F(3, 5), fullrank[1])],
    ]
    for b in (1, 2, 3):
        moments = [ensemble_mean(e) for e in ensembles[:b]]
        actual = matrix_absence_ensemble(ensembles[:b])
        prediction = correlators_to_probabilities(*mean_map_independent(moments))
        check("absence_public_record_ensemble_b" + str(b), actual, density(prediction))
        actual_d = matrix_absence_ensemble(ensembles[:b], "sequential_dejmps")
        pred_d = correlators_to_probabilities(*sequential_dejmps_mean_map(moments))
        check("absence_DEJMPS_ensemble_b" + str(b), actual_d, density(pred_d))
    return {"two_pair_cases": 64, "ordinary_six_qubit_cases": len(triples),
            "DEJMPS_six_qubit_cases": 8, "rotated_batch_six_qubit_cases": 8,
            "absence_ensemble_depths": [1, 2, 3]}


def symbolic_checks():
    q, yz, yx, yy = sp.symbols("q yZ yX yY")
    weights = correlators_to_probabilities(q, yz, yx, yy)
    residuals = {}
    for b in (1, 2, 3):
        output = [0, 0, 0, 0]
        for event in product(range(5), repeat=b):
            present = [label for label in event if label != 4]
            if not present or len({label & 1 for label in present}) != 1:
                continue
            out_x = present[0] & 1
            out_z = 0
            for label in present:
                out_z ^= label >> 1
            weight = sp.prod(1 - q if label == 4 else weights[label] for label in event)
            output[out_x + 2 * out_z] += weight
        moments = probabilities_to_correlators(output)
        prediction = mean_map_iid(q, yz, yx, yy, b)
        differences = [sp.expand(a - z) for a, z in zip(moments, prediction)]
        exact("symbolic_iid_b" + str(b), differences, [0] * 4)
        residuals[str(b)] = [str(d) for d in differences]
    return {"enumerated_slot_events": {str(b): 5**b for b in (1, 2, 3)},
            "four_polynomial_residuals": residuals}


def rational_checks():
    for b in (1, 2, 3, 5, 6):
        for q, m, c in [(F(3, 4), F(1, 2), F(3, 5)),
                         (F(1), F(2, 3), F(4, 5)), (F(0), F(0), F(1, 2))]:
            rank4 = bell_mean_step(q, m, q, m, (c, F(1), c), b)
            q2, m2 = moment_step(q, m, c, b)
            exact("rank_two_embedding", rank4, (q2, m2, q2, m2))
    a = tuple(map(F, (".6", ".1", ".2", ".1")))
    bb = tuple(map(F, (".55", ".05", ".1", ".3")))
    third = tuple(map(F, (".45", ".15", ".25", ".15")))
    ordinary = bilateral_cnot_accept(a, bb)
    dejmps = dejmps_binary_unnormalized(a, bb)
    exact("BCNOT_counterexample_mass", sum(ordinary), F(59, 100))
    exact("DEJMPS_counterexample_mass", sum(dejmps), F(16, 25))
    seq3 = sequential_dejmps_unnormalized([a, bb, third])
    rot3 = rotated_batch_unnormalized([a, bb, third])
    exact("binary_vs_batch_are_distinct", seq3 != rot3, True)
    # Undoing the output frame after each binary map is a DIFFERENT protocol.
    conjugated12 = opposite_x_quarter_turn_probs(dejmps)
    conjugated123 = opposite_x_quarter_turn_probs(dejmps_binary_unnormalized(conjugated12, third))
    exact("conjugated_frame_composition", conjugated123,
          rotated_batch_unnormalized([a, bb, third], undo_output=True))
    ca = tuple(map(F, (".9", ".04", ".03", ".03")))
    cb = tuple(map(F, (".3", ".25", ".25", ".2")))
    average = tuple((x + y) / 2 for x, y in zip(ca, cb))
    moments = probabilities_to_correlators(average)
    full_record = (concurrence_of_normalized_bell_state(ca) +
                   concurrence_of_normalized_bell_state(cb)) / 2
    collapsed = weighted_concurrence_of_mean_substate(average)
    exact("full_record_mean_concurrence", full_record, F(2, 5))
    exact("collapsed_state_concurrence", collapsed, F(1, 5))
    tail_full = sum(F(1, 2) for p in (ca, cb)
                    if concurrence_of_normalized_bell_state(p) >= F(3, 5))
    tail_collapsed = F(int(concurrence_of_normalized_bell_state(average) >= F(3, 5)))
    exact("record_tail", tail_full, F(1, 2))
    exact("collapsed_tail", tail_collapsed, F(0))
    return {
        "rotation_counterexample": {"input_a": a, "input_b": bb,
            "ordinary_output_weights": ordinary, "ordinary_success": sum(ordinary),
            "DEJMPS_output_weights": dejmps, "DEJMPS_success": sum(dejmps)},
        "three_input_protocol_counterexample": {"input_c": third,
            "sequential_DEJMPS_weights": seq3, "rotated_batch_weights": rot3,
            "sequential_success": sum(seq3), "rotated_batch_success": sum(rot3)},
        "mean_substate_insufficiency": {
            "interpretation": "Public record distinguishes two full-rank conditional states; not hidden Bell-label access",
            "ensemble_A": [[F(1, 2), ca], [F(1, 2), cb]],
            "ensemble_B": [[F(1), average]], "shared_mean_moments": moments,
            "E_concurrence_A": full_record, "E_concurrence_B": collapsed,
            "concurrence_threshold": F(3, 5), "tail_A": tail_full, "tail_B": tail_collapsed},
    }


def serialize(item):
    if isinstance(item, F):
        return {"fraction": str(item), "decimal": float(item)}
    if isinstance(item, dict):
        return {k: serialize(v) for k, v in item.items()}
    if isinstance(item, (list, tuple)):
        return [serialize(v) for v in item]
    return item


def main():
    matrix_summary = density_matrix_checks()
    symbolic = symbolic_checks()
    exact_examples = rational_checks()
    report = {
        "all_passed": True,
        "run_order": ["independent full density matrices", "symbolic Bell-label enumeration", "exact rational regressions"],
        "bell_order": BELL_ORDER, "correlator_order": CORRELATOR_ORDER,
        "matrix_cases": matrix_summary, "symbolic_checks": symbolic,
        "floating_checks": {k: {"count": COUNTS[k], "max_absolute_error": ERRORS[k]}
                            for k in sorted(COUNTS)},
        "exact_check_counts": EXACT_COUNTS,
        "total_floating_assertions": sum(COUNTS.values()),
        "total_exact_assertions": sum(EXACT_COUNTS.values()),
        "exact_examples": exact_examples,
        "conclusions": [
            "Candidate four-power formula is exact for the declared ordinary Z-parity batch protocol with independent inputs and absence.",
            "A DEJMPS step includes opposite local input rotations; it is not in general an output permutation of the ordinary map.",
            "Repeated standard DEJMPS and once-rotated batch purification differ for three available inputs.",
            "Both explicitly specified protocols close the unnormalized mean Bell substate under independent quality-independent input order.",
            "Four mean moments do not determine expected record-conditioned concurrence or heralded concurrence tails.",
            "This audit establishes algebra and physical convention, not novelty, full Bell-state critical behavior, or resource advantage."],
        "primary_source_checked": {"doi": "10.1103/PhysRevLett.77.2818",
            "url": "https://arxiv.org/abs/quant-ph/9604039",
            "scope": "opposite Rx rotations, bilateral CNOT and accept coincident targets, Eqs. (2)-(8); no security claim assessed"}
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(serialize(report), indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": True, "matrix_cases": matrix_summary,
        "floating_assertions": report["total_floating_assertions"],
        "exact_assertions": report["total_exact_assertions"],
        "maximum_matrix_error": max(ERRORS.values()), "audit": str(OUT / "audit.json")}, indent=2))


if __name__ == "__main__":
    main()
