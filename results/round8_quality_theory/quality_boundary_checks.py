"""Exact algebra and rational brackets for the b=3 quality-gate theorem.

This script checks the algebraic splice, not the previously certified global
extinction/persistence proofs or the general heralded-quality tail theorem.
Only fractions/symbolic identities determine classifications and brackets.
Decimal values and log-probability estimates are display aids.
"""
from __future__ import annotations

import csv
import json
import math
from fractions import Fraction as F
from pathlib import Path

import sympy as sp

HERE = Path(__file__).resolve().parent
CSTAR = F(49, 75)


def h3(t):
    return (3 * t + t**3) / (1 + 3 * t**2)


def h4(t):
    return 4 * t * (1 + t**2) / (1 + 6 * t**2 + t**4)


def bulk_polynomial(c: F, h: F) -> F:
    """Sign of U_*(c)^2-h^2 for c>1/3."""
    return 3 * c - 1 - h**2 * c**2 * (3 - c)


def root_polynomial(c: F, h: F) -> F:
    """Sign of V_*(c)^2-h^2 for c>1/3, root degree 4."""
    return (1 + c)**2 * (3 * c - 1) * (3 - c) - h**2 * (6 * c - c**2 - 1)**2


def bracket(h: F, root: bool, bits: int = 48):
    poly = root_polynomial if root else bulk_polynomial
    lo, hi = F(1, 3), F(1)
    assert poly(lo, h) < 0 < poly(hi, h)
    for _ in range(bits):
        mid = (lo + hi) / 2
        v = poly(mid, h)
        if not v:
            return mid, mid, F(0), F(0)
        if v < 0:
            lo = mid
        else:
            hi = mid
    assert poly(lo, h) < 0 < poly(hi, h)
    return lo, hi, poly(lo, h), poly(hi, h)


def classify(c: F, h: F, root: bool):
    assert 0 <= c <= 1 and 0 < h < 1
    if c == 1:
        return "probability_identically_one", None
    if c <= CSTAR:
        return "tail_tends_to_zero_by_mean_extinction", None
    p = (root_polynomial if root else bulk_polynomial)(c, h)
    if p > 0:
        return "strictly_positive_liminf", p
    if p == 0:
        return "support_endpoint_tail_tends_to_zero", p
    return "eventually_exactly_zero_by_support", p


def stringify(v):
    if isinstance(v, F):
        return str(v)
    if isinstance(v, dict):
        return {k: stringify(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [stringify(x) for x in v]
    return v


def exact_amplification_example():
    # A conservative rational specialization of the round-4 persistence proof.
    c, d, delta = F(7, 10), F(1, 100), F(1, 50)
    assert 0 < d <= F(1, 20)
    assert 1 - 7 * d / 5 > 0
    assert (1 - 7 * d / 5)**2 >= CSTAR / c
    assert delta**2 <= d / 18
    k = 0
    while F(2, 3)**k / 10 > d / 2:
        k += 1
    n_adjust = 2 + k
    growth = 3 * c * (F(5, 7) - d / 2)**2
    assert growth > 1
    mean_lower = (3 * c / 4)**(n_adjust + 1) * delta
    grid = 10**12
    seed = F((mean_lower * grid / 2).__floor__(), grid)
    assert 0 < seed < mean_lower
    seed_probability = (mean_lower - seed) / (1 - seed)
    target = F(9, 10)
    a, trace = seed, []
    while a < target:
        exact = h3(c * a)
        nxt = F((exact * grid).__floor__(), grid)
        assert a < nxt <= exact
        trace.append({"input": a, "exact_image": exact, "certified_floor": nxt})
        a = nxt
        assert len(trace) < 100
    depth = len(trace)
    # p_3(y)=(1+3y^2)/4 >= 1/4. No gigantic rational power is materialized.
    exponent_seed = 3**depth
    exponent_quarter = (exponent_seed - 1) // 2
    log10_display = (exponent_seed * math.log10(float(seed_probability))
                     - exponent_quarter * math.log10(4))
    return {
        "c": c, "target_h": target, "d": d, "delta": delta,
        "adjustment_steps_N": n_adjust, "small_quality_growth": growth,
        "uniform_mean_lower_bound": mean_lower, "seed_quality": seed,
        "seed_tail_probability_lower_bound": seed_probability,
        "certified_amplification_layers_L": depth,
        "quality_floor_after_L": a,
        "tail_lower_bound_expression": "seed_tail_probability_lower_bound^a / 4^b",
        "exponent_a": exponent_seed, "exponent_b": exponent_quarter,
        "log10_lower_bound_display_only": log10_display,
        "finite_amplification_exact_trace": trace,
        "interpretation": "Conservative existence certificate, not an estimated delivery probability.",
    }


def main():
    c, u, t, s, h = sp.symbols("c u t s h", real=True)
    identities = {}
    identities["b3_fixed_point_factorization"] = sp.factor(h3(c*u)-u)
    assert sp.cancel(h3(c*u)-u -
                     u*((3*c-1)-c**2*(3-c)*u**2)/(1+3*c**2*u**2)) == 0
    cinv = (1+3*s)/(3+s)
    assert sp.cancel((3*cinv-1)/(3-cinv)-s) == 0
    assert sp.cancel(sp.diff((3*c-1)/(3-c), c)-8/(3-c)**2) == 0
    assert sp.cancel(t/h3(t)-(1+3*t**2)/(3+t**2)) == 0
    root_square = (1+c)**2*(3*c-1)*(3-c)/(6*c-c**2-1)**2
    assert sp.cancel(h4(t)**2-root_square.subs(c, (1+3*t**2)/(3+t**2))) == 0
    pb = 3*c-1-h**2*c**2*(3-c)
    assert sp.expand(sp.diff(pb, c)-3*(1-h**2*(2*c-c**2))) == 0
    identities["bulk_support_U_squared"] = (3*c-1)/(c**2*(3-c))
    identities["root4_support_V_squared"] = root_square
    identities["inverse_c_from_t"] = (1+3*t**2)/(3+t**2)
    identities["bulk_polynomial_derivative"] = sp.factor(sp.diff(pb, c))
    sstar = (3*CSTAR-1)/(3-CSTAR)
    assert sstar == F(9, 22)
    ubulk2 = sstar / CSTAR**2
    vroot2 = 16*sstar*(1+sstar)**2/(1+6*sstar+sstar**2)**2
    assert ubulk2 == F(50625, 52822)
    assert vroot2 == F(8184**2, 22*1753**2)

    tables = []
    fidelities = [F(85,100), F(95,100), F(98,100), F(99,100),
                  F(995,1000), F(999,1000), F(9999,10000)]
    for fmin in fidelities:
        hval = 2*fmin-1
        row = {"F_min": fmin, "h": hval}
        for root, name in [(False,"bulk"), (True,"root4")]:
            lo, hi, flo, fhi = bracket(hval, root)
            total_lo, total_hi = max(CSTAR, lo), max(CSTAR, hi)
            row[name] = {
                "support_lower": lo, "support_upper": hi,
                "polynomial_at_lower": flo, "polynomial_at_upper": fhi,
                "total_threshold_lower": total_lo,
                "total_threshold_upper": total_hi,
                "support_midpoint_display": float((lo+hi)/2),
                "total_midpoint_display": float((total_lo+total_hi)/2),
                "threshold_is_exactly_mean": hi < CSTAR,
                "comparison": "c must be strictly above the exact threshold",
            }
        tables.append(row)

    endpoint_c = F(21,31)
    assert (1+3*F(2,3)**2)/(3+F(2,3)**2) == endpoint_c
    assert h3(F(2,3)) == F(62,63)
    assert h4(F(2,3)) == F(312,313)
    assert bulk_polynomial(endpoint_c,F(62,63)) == 0
    assert root_polynomial(endpoint_c,F(312,313)) == 0
    raw_cases = [
        ("below_mean",F(13,20),F(9,10),False),
        ("at_mean",CSTAR,F(9,10),False),
        ("bulk_positive_low",F(33,50),F(9,10),False),
        ("bulk_positive_high",F(33,50),F(49,50),False),
        ("bulk_forbidden_high",F(33,50),F(99,100),False),
        ("root_positive_high",F(33,50),F(99,100),True),
        ("root_forbidden_high",F(33,50),F(499,500),True),
        ("bulk_endpoint_below",endpoint_c,F(49,50),False),
        ("bulk_endpoint_exact",endpoint_c,F(62,63),False),
        ("bulk_endpoint_above",endpoint_c,F(99,100),False),
        ("root_endpoint_below",endpoint_c,F(199,200),True),
        ("root_endpoint_exact",endpoint_c,F(312,313),True),
        ("root_endpoint_above",endpoint_c,F(499,500),True),
        ("perfect_edges",F(1),F(999,1000),True),
        ("separable_edges",F(0),F(9,10),False),
    ]
    cases = []
    for name, cval, hval, root in raw_cases:
        outcome, value = classify(cval,hval,root)
        cases.append({"name": name, "c": cval, "h": hval,
                      "F_min":(1+hval)/2,"observable":"root4" if root else "bulk",
                      "exact_classification": outcome,"support_polynomial":value})

    cert = {
        "scope":"b=3; perfect boundary; declared available-input/all-success-abort protocol; full public herald records",
        "proof_dependencies":["../round3_theory/GLOBAL_BOUNDARY_ZH.md",
                              "../round4_positive/notes.md",
                              "../round3_theory/QUALITY_GATE_REVIEW_ZH.md"],
        "warning":"This checks algebra and rational parameter signs; it does not re-prove the three proof dependencies.",
        "identities":{k:str(v) for k,v in identities.items()},
        "mean_threshold":CSTAR,
        "bulk_crossover_h_squared":ubulk2,
        "root4_crossover_h_squared":vroot2,
        "bulk_crossover_h_display":math.sqrt(float(ubulk2)),
        "root4_crossover_h_display":math.sqrt(float(vroot2)),
        "threshold_brackets":tables,
        "suggested_exact_tests":cases,
        "conservative_positive_probability_example":exact_amplification_example(),
    }
    (HERE/"quality_boundary_certificate.json").write_text(
        json.dumps(stringify(cert),indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    with (HERE/"quality_boundaries.csv").open("w",newline="",encoding="utf-8") as fh:
        writer=csv.writer(fh)
        writer.writerow(["F_min_exact","h_exact","bulk_threshold_lower_exact",
                         "bulk_threshold_upper_exact","bulk_display",
                         "root4_threshold_lower_exact","root4_threshold_upper_exact","root4_display"])
        for row in tables:
            writer.writerow([row["F_min"],row["h"],
                             row["bulk"]["total_threshold_lower"],row["bulk"]["total_threshold_upper"],
                             row["bulk"]["total_midpoint_display"],
                             row["root4"]["total_threshold_lower"],row["root4"]["total_threshold_upper"],
                             row["root4"]["total_midpoint_display"]])
    print("Exact identities, rational threshold brackets, and 15 test classifications passed.")
    print("F_min; bulk threshold; root4 threshold (decimals for display only)")
    for row in tables:
        print(f"{float(row['F_min']):.4f}; {row['bulk']['total_midpoint_display']:.12f}; {row['root4']['total_midpoint_display']:.12f}")
    ex=cert["conservative_positive_probability_example"]
    print("Constructive example: L=",ex["certified_amplification_layers_L"],
          "; log10(lower bound) display=",ex["log10_lower_bound_display_only"])


if __name__ == "__main__":
    main()
