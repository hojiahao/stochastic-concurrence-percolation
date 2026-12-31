"""Exact algebraic guards for theorem-level prior-art comparisons.

These checks establish transformations and non-equivalence examples. They do
not certify originality, a global phase boundary, or completeness of a search.
Run from the project root with the existing SymPy environment.
"""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import sympy as s


def main() -> None:
    q, m, c = s.symbols("q m c", real=True)
    alpha, beta, empty = (q + m) / 2, (q - m) / 2, 1 - q
    incoming_plus = (1 + c) * alpha / 2 + (1 - c) * beta / 2
    incoming_minus = (1 - c) * alpha / 2 + (1 + c) * beta / 2
    exact_mapping = []
    for b in range(2, 9):
        plus = (incoming_plus + empty) ** b - empty**b
        minus = (incoming_minus + empty) ** b - empty**b
        ap, am = 1 - q / 2 + c * m / 2, 1 - q / 2 - c * m / 2
        q_out, m_out = ap**b + am**b - 2 * empty**b, ap**b - am**b
        assert s.expand(plus + minus - q_out) == 0
        assert s.expand(plus - minus - m_out) == 0
        exact_mapping.append({"b": b, "q_identity": True, "m_identity": True})

    b = 3
    ap, am = 1 - q / 2 + c * m / 2, 1 - q / 2 - c * m / 2
    q_out, m_out = ap**b + am**b - 2 * (1 - q) ** b, ap**b - am**b
    f = s.factor(q_out.subs(m, 0))
    physical_nonzero_fixed = s.Rational(4, 7)
    assert s.simplify(f.subs(q, physical_nonzero_fixed) - physical_nonzero_fixed) == 0
    transverse = s.factor(s.diff(m_out, m).subs({m: 0, q: physical_nonzero_fixed}))
    critical = s.solve(transverse - 1, c)[0]
    assert critical == s.Rational(49, 75)
    assert s.diff(f, q).subs(q, physical_nonzero_fixed) == -s.Rational(3, 7)

    # The original effective-branch scalar closure has a different local
    # stability mechanism. Its dependence on the joint-success probability
    # must not be confused with conditional-mean compression preserving q.
    x = s.symbols("x", real=True)
    scalar_stability = []
    for degree in range(2, 9):
        probability = ((1 + x) ** degree + (1 - x) ** degree) / 2**degree
        scalar_map = s.tanh(degree * probability * s.atanh(x))
        derivative = s.simplify(s.diff(scalar_map, x).subs(x, 0))
        assert derivative == s.Rational(degree, 2 ** (degree - 1))
        assert derivative <= 1
        scalar_stability.append({"b": degree, "A_derivative_at_zero": str(derivative),
                                 "A_of_c_x_derivative": str(c * derivative)})

    # Standard evidence reliability discounting shrinks both singleton masses,
    # whereas the BSC preserves their sum. Matching the bias is insufficient.
    discount_q = c * q
    discount_m = c * m
    bsc_q = s.simplify(incoming_plus + incoming_minus)
    bsc_m = s.simplify(incoming_plus - incoming_minus)
    assert bsc_q == q and bsc_m == discount_m
    assert s.simplify(bsc_q - discount_q) == q * (1 - c)

    example = {q: s.Integer(1), m: s.Integer(1), c: s.Rational(3, 5)}
    input_noise = (s.factor(q_out.subs(example)), s.factor(m_out.subs(example)))
    output_noise = (
        s.factor(q_out.subs(c, 1).subs(example)),
        s.factor((c * m_out.subs(c, 1)).subs(example)),
    )
    assert input_noise != output_noise

    def joint(labels: tuple[int, ...]) -> int:
        nonzero = [x for x in labels if x]
        return nonzero[0] if nonzero and len(set(nonzero)) == 1 else 0

    def yager(labels: tuple[int, ...]) -> int:
        sets = {1: frozenset({1}), -1: frozenset({-1}), 0: frozenset({-1, 1})}
        intersection = set({-1, 1})
        for x in labels:
            intersection.intersection_update(sets[x])
        if not intersection or len(intersection) == 2:
            return 0
        return next(iter(intersection))

    truth_tables = []
    for degree in range(2, 9):
        count = 0
        for labels in product((-1, 0, 1), repeat=degree):
            assert joint(labels) == yager(labels)
            count += 1
        truth_tables.append({"b": degree, "rows": count, "differences": 0})

    labels = (1, -1, 1)
    sequential = 0
    for x in labels:
        sequential = joint((sequential, x))
    assert sequential == 1 and joint(labels) == 0

    # One BSC branch explicitly shows that original correctness probability
    # and correlation must not be confused when checking a reported threshold.
    eps = s.factor((1 - critical) / 2)
    correctness = s.factor((1 + critical) / 2)
    assert eps == s.Rational(13, 75) and correctness == s.Rational(62, 75)

    result = {
        "scope": "Exact transformations only; no originality or global-dynamics claim.",
        "yager_bsc_polynomial_mapping": exact_mapping,
        "truth_table_mapping": truth_tables,
        "b3_local_calculation": {
            "zero_bias_map": str(f),
            "physical_nonzero_q_fixed": str(physical_nonzero_fixed),
            "q_direction_eigenvalue": "-3/7",
            "bias_direction_eigenvalue": str(transverse),
            "local_c_crossing": str(critical),
            "equivalent_bsc_flip_probability": str(eps),
            "equivalent_bsc_correct_probability": str(correctness),
            "warning": "This local calculation does not prove all-initial-state extinction, persistence, or continuous onset.",
        },
        "original_scalar_zero_stability": {
            "rows": scalar_stability,
            "conclusion": "For b>=2 and 0<=c<1 the zero of A_b(c*x) is locally attracting; this alone is not a global discontinuity theorem.",
            "comparison": "The exact kernel preserves a nonzero presence background; for b=3 its zero-quality background has bias multiplier 75*c/49.",
        },
        "bsc_vs_reliability_discount": {
            "bsc": {"q": str(bsc_q), "m": str(bsc_m)},
            "discount": {"q": str(discount_q), "m": str(discount_m)},
            "q_difference": str(s.factor(bsc_q - discount_q)),
        },
        "input_bsc_vs_output_bsc_counterexample": {
            "b": 3, "q": "1", "m": "1", "c": "3/5",
            "input_bsc_Q_M": [str(x) for x in input_noise],
            "output_bsc_Q_M": [str(x) for x in output_noise],
        },
        "simultaneous_vs_sequential_counterexample": {
            "labels": list(labels), "simultaneous": joint(labels), "sequential": sequential,
            "warning": "Known non-associativity, not a proposed new result.",
        },
    }
    output = Path(__file__).resolve().parents[1] / "results" / "round6_equivalence" / "algebraic_checks.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "polynomial_identities": 14,
                      "truth_table_rows": sum(x["rows"] for x in truth_tables),
                      "local_c_crossing": str(critical), "all_checks_passed": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
