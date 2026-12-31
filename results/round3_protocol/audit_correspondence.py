"""Small, independent checks of Eq. (9) and a fixed one-shot instrument.

Run from any directory with Python 3.10+. Only the standard library is needed.
All probabilistic examples use exact Fractions; only tanh analytic continuations
are floating point. Outputs remain in this script's own research-result folder.
"""
from __future__ import annotations

import csv
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from math import atanh, comb, isclose, prod, tanh
from pathlib import Path


HERE = Path(__file__).resolve().parent


def accepted_event(y, b):
    """Enumerate all 2^b hidden Bell labels, not the closed probability formula."""
    q, m = F(0), F(0)
    for bits in product((-1, 1), repeat=b):
        weight = prod(((1 + bit * y) / 2 for bit in bits), start=F(1))
        if all(bit == bits[0] for bit in bits):
            q += weight
            m += weight * bits[0]
    return q, m, m / q


def g_integer(y, n):
    if n == 0:
        return F(0)
    positive, negative = (1 + y) ** n, (1 - y) ** n
    return (positive - negative) / (positive + negative)


def p_integer(y, n):
    if n < 1:
        raise ValueError("empty input is not a successful quantum pair")
    return ((1 + y) ** n + (1 - y) ** n) / 2 ** n


def exact_available_protocol(values, probabilities, b):
    """Enumerate input-quality mixtures and the one-shot accepted output branch."""
    distribution = {None: F(0)}
    for indices in product(range(len(values)), repeat=b):
        weight = prod((probabilities[i] for i in indices), start=F(1))
        present = [values[i] for i in indices if values[i] is not None]
        if not present:
            distribution[None] += weight
            continue
        correct = prod(((1 + x) / 2 for x in present), start=F(1))
        wrong = prod(((1 - x) / 2 for x in present), start=F(1))
        success = correct + wrong
        quality = (correct - wrong) / success
        distribution[quality] = distribution.get(quality, F(0)) + weight * success
        distribution[None] += weight * (1 - success)
    return {x: p for x, p in distribution.items() if p}


def summary(distribution, h):
    q = sum((p for x, p in distribution.items() if x is not None), F(0))
    m = sum((x * p for x, p in distribution.items() if x is not None), F(0))
    tail = sum((p for x, p in distribution.items() if x is not None and x >= h), F(0))
    return {"q": str(q), "m": str(m), "tail": str(tail),
            "distribution": {str(x): str(p) for x, p in distribution.items()}}


def main():
    rows = []
    for b, y in product((2, 3, 4), (F(1, 5), F(3, 5), F(4, 5))):
        p, mean, accepted_quality = accepted_event(y, b)
        assert p == p_integer(y, b)
        assert accepted_quality == g_integer(y, b)
        assert mean == p * accepted_quality
        independent_count_mean = F(0)
        independent_count_physical_mean = F(0)
        for n in range(b + 1):
            probability = comb(b, n) * p**n * (1 - p)**(b - n)
            quality = g_integer(y, n)
            independent_count_mean += probability * quality
            if n:
                independent_count_physical_mean += probability * p_integer(y, n) * quality
        paper_map = tanh(float(b * p) * atanh(float(y)))
        assert float(mean) < float(independent_count_mean) < paper_map
        rows.append({"b": b, "y": str(y), "joint_p": str(p),
                     "conditional_quality": str(accepted_quality),
                     "same_instrument_exact_mean": str(mean),
                     "same_instrument_exact_mean_float": float(mean),
                     "paper_fractional_count_map": paper_map,
                     "binomial_count_deterministic_concentration_mean": str(independent_count_mean),
                     "binomial_count_deterministic_concentration_mean_float": float(independent_count_mean),
                     "binomial_count_then_actual_purification_mean": str(independent_count_physical_mean),
                     "paper_minus_same_instrument_exact": paper_map - float(mean)})

    source_root = HERE.parents[1] / "sources"
    source_hashes = {name: sha256((source_root / name).read_bytes()).hexdigest()
                     for name in ("wang_mixed_state_commphys_2026.pdf", "commphys_supporting_information.pdf")}

    # Identical physical protocol, only the input conditional quality distribution changes.
    mixed = exact_available_protocol([F(1, 5), F(4, 5)], [F(1, 2), F(1, 2)], 2)
    collapsed = exact_available_protocol([F(1, 2)], [F(1)], 2)
    a, bsummary = summary(mixed, F(17, 20)), summary(collapsed, F(17, 20))
    assert (a["q"], a["m"]) == (bsummary["q"], bsummary["m"]) == ("5/8", "1/2")
    assert a["tail"] == "99/200" and bsummary["tail"] == "0"

    y, degree = F(3, 5), 3
    cavity_count = (degree - 1) * p_integer(y, degree - 1)
    cavity_value = tanh(float(cavity_count) * atanh(float(y)))
    root46_count = degree * p_integer(y, degree)
    root48_count = 1 + cavity_count
    root46 = tanh(float(root46_count) * atanh(float(y)))
    root48 = tanh(float(root48_count) * atanh(float(y)))
    assert root48 > root46
    assert isclose(root48, (cavity_value + float(y)) / (1 + cavity_value * float(y)), abs_tol=2e-15)

    with (HERE / "single_layer_comparison.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "source_sha256": source_hashes,
        "rows": rows,
        "fixed_protocol_quality_mean_collapse": {"threshold_c": "17/20", "original": a, "collapsed": bsummary},
        "root_convention_example": {
            "degree": degree, "y": str(y), "fixed_point_implied_c": float(y) / cavity_value,
            "cavity_value": cavity_value, "s46_root_count": str(root46_count),
            "s48_root_count": str(root48_count), "s46_root": root46, "s48_root": root48,
        },
        "checks": {
            "single_module_hidden_Bell_patterns": sum(3 * 2**n for n in (2, 3, 4)),
            "fraction_exact_single_layer_cases": len(rows),
            "three_way_strict_inequality_cases": len(rows),
            "same_protocol_mean_preservation_and_tail_difference": True,
            "root_convention_formula_and_difference": True,
        },
    }
    (HERE / "audit_results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"checks": result["checks"], "example_b2_y06": rows[1],
                      "root_conventions": result["root_convention_example"]}, indent=2))


if __name__ == "__main__":
    main()
