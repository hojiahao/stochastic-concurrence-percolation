"""Exact matched-protocol distribution and information-compression audit.

All finite distributions use Fraction. No probabilities are dropped or rounded.
The physical kernel is imported unchanged. Paper Eq. (9) is reported separately.
"""
from __future__ import annotations

from fractions import Fraction as F
from itertools import product
from pathlib import Path
import csv
import json
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from src.stochastic_tree import distribution_step, distribution_moments, moment_step
from src.self_averaging import cavity_step, root_s46

RECORD_REGIMES = {
    "full_history": "all executed subtree and current herald records",
    "compressed_children": "child presence only; current module herald records retained",
    "presence_only": "final output presence only",
}
TAIL_SEMANTICS = (
    "P(present and concurrence of the conditional density matrix given the "
    "specified retained records >= h); not a hidden Bell-label event"
)


def compress_distribution(distribution):
    """Forget conditional-quality records, while retaining the presence flag.

    This is not independent edge deletion or a change in the acceptance rule.
    A present zero-quality pair remains distinct from an absent pair.
    """
    q, m = distribution_moments(distribution)
    result = {None: 1-q} if q < 1 else {}
    if q:
        result[m/q] = q
    return result


def tail(distribution, threshold):
    """Threshold the state conditioned on this distribution's retained records.

    This is not the probability that an unobserved Bell component passes a gate.
    Absence never passes, including h=0.
    """
    return sum((p for quality, p in distribution.items()
                if quality is not None and quality >= threshold), F(0))


def validate(distribution):
    assert sum(distribution.values(), F(0)) == 1
    assert all(p >= 0 for p in distribution.values())
    assert all(quality is None or 0 <= quality <= 1 for quality in distribution)


def serialized_distribution(distribution):
    return [{"concurrence": None if quality is None else str(quality),
             "probability": str(probability)}
            for quality, probability in sorted(
                distribution.items(), key=lambda item: (item[0] is not None,
                                                         item[0] or F(0)))]


def matched_layers(branches, edge_c, max_depth=3):
    """Yield cavity/root comparisons from the identical perfect boundary.

    full_history retains every child quality record. compressed_children retains
    current-module records but forgets older child quality records. presence_only
    also forgets the current quality record, retaining only output availability.
    """
    full = compressed = {F(1): F(1)}
    paper_cavity = 1.0
    for depth in range(1, max_depth+1):
        prior_full, prior_compressed = full, compressed
        prior_paper = paper_cavity
        body_outputs = None
        for geometry, arity in (("cavity", branches), ("root", branches+1)):
            detailed = distribution_step((prior_full,)*arity, edge_c)
            retained_current = distribution_step((prior_compressed,)*arity, edge_c)
            presence_only = compress_distribution(retained_current)
            expected = moment_step(*distribution_moments(prior_full), edge_c, arity)
            for distribution in (detailed, retained_current, presence_only):
                validate(distribution)
                assert distribution_moments(distribution) == expected
            expected_compressed = moment_step(
                *distribution_moments(prior_compressed), edge_c, arity)
            assert expected == expected_compressed
            paper_value = float(cavity_step(prior_paper, float(edge_c), branches+1)
                                if geometry == "cavity" else
                                root_s46(prior_paper, float(edge_c), branches+1))
            yield {
                "branches": branches, "root_degree": branches+1,
                "geometry": geometry, "module_arity": arity,
                "depth": depth, "edge_c": edge_c,
                "raw_edge_copies": (sum(branches**j for j in range(1, depth+1))
                                    if geometry == "cavity" else
                                    (branches+1)*sum(branches**j for j in range(depth))),
                "full_history": detailed,
                "compressed_children": retained_current,
                "presence_only": presence_only,
                "full_child_support": len(prior_full),
                "compressed_child_support": len(prior_compressed),
                "ordered_full_combinations": len(prior_full)**arity,
                "ordered_compressed_combinations": len(prior_compressed)**arity,
                "paper_scalar_s46": paper_value,
            }
            if geometry == "cavity":
                body_outputs = detailed, presence_only, paper_value
        full, compressed, paper_cavity = body_outputs


def write_csv(filename, rows):
    with (HERE/filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_paper_ordering_reversal():
    """Interval check: the local Jensen ordering is not a whole-tree bound.

    This compares explicitly different closures, and does not assign causality.
    """
    from mpmath import iv
    iv.dps = 60
    cc = iv.mpf(3)/5

    def paper_map(value, arity):
        y = cc*value
        probability = ((1+y)**arity+(1-y)**arity)/(2**arity)
        exponent = arity*probability*iv.log((1+y)/(1-y))
        exponential = iv.exp(exponent)
        return (exponential-1)/(exponential+1)

    x = iv.mpf(1)
    q = m = F(1)
    rows = []
    for depth in range(1, 4):
        for geometry, arity in (("cavity", 3), ("root", 4)):
            paper = paper_map(x, arity)
            _, exact_m = moment_step(q, m, F(3,5), arity)
            exact_interval = iv.mpf(exact_m.numerator)/exact_m.denominator
            relation = ">" if paper.a > exact_interval.b else "<" if paper.b < exact_interval.a else "unresolved"
            assert relation != "unresolved"
            if depth == 1:
                assert relation == ">"
            if depth == 3:
                assert relation == "<"
            rows.append({"geometry": geometry, "depth": depth, "body_branches": 3,
                "edge_c": "3/5", "paper_interval": str(paper),
                "exact_declared_protocol_m": str(exact_m),
                "paper_minus_m_interval": str(paper-exact_interval),
                "strict_relation": relation})
        x = paper_map(x, 3)
        q, m = moment_step(q, m, F(3,5), 3)
    return {"arithmetic": "mpmath.iv at 60 decimal digits; exact Fraction comparator",
            "rows": rows,
            "scope": "finite-tree ordering counterexample, not a causal attribution or a phase theorem"}


def run():
    started = time.perf_counter()
    thresholds = tuple(map(F, ("0", "1/5", "1/2", "7/10", "4/5",
                               "17/20", "9/10", "19/20", "49/50")))
    edge_values = tuple(map(F, ("3/5", "49/75", "7/10", "4/5", "9/10")))
    summary_rows, tail_rows, separate_paper_rows, saved = [], [], [], []
    models = ("full_history", "compressed_children", "presence_only")
    max_bits = 0
    for branches, edge_c in product((2, 3), edge_values):
        for case in matched_layers(branches, edge_c, 3):
            label = {key: case[key] for key in ("branches", "root_degree", "geometry",
                     "module_arity", "depth", "raw_edge_copies")}
            label["edge_c"] = str(edge_c)
            q, m = distribution_moments(case["full_history"])
            conditional = m/q if q else None
            summary_rows.append({**label,
                "q_exact": str(q), "q": float(q),
                "m_exact": str(m), "m": float(m),
                "conditional_mean_exact": str(conditional),
                "conditional_mean": float(conditional) if conditional is not None else "",
                "q_m_equal_all_three_models": True,
                "full_support": len(case["full_history"]),
                "compressed_children_support": len(case["compressed_children"]),
                "presence_only_support": len(case["presence_only"]),
                "ordered_full_combinations": case["ordered_full_combinations"],
                "ordered_compressed_combinations": case["ordered_compressed_combinations"]})
            for threshold in thresholds:
                exact_tail = tail(case["full_history"], threshold)
                for model in models:
                    probability = tail(case[model], threshold)
                    tail_rows.append({**label, "threshold_c": str(threshold),
                        "fidelity_threshold": str((1+threshold)/2), "model": model,
                        "retained_records": RECORD_REGIMES[model],
                        "tail_event_definition": TAIL_SEMANTICS,
                        "tail_exact": str(probability), "tail": float(probability),
                        "difference_from_full_exact": str(probability-exact_tail),
                        "difference_from_full": float(probability-exact_tail)})
            separate_paper_rows.append({**label,
                "paper_scalar_s46": case["paper_scalar_s46"],
                "declared_protocol_q": float(q),
                "declared_protocol_unconditional_m": float(m),
                "declared_protocol_conditional_mean": float(conditional),
                "interpretation": "paper fractional-count scalar, not a probability or the conditional-mean compression"})
            saved.append({**label, "models": {
                model: serialized_distribution(case[model]) for model in models}})
            for model in models:
                for quality, probability in case[model].items():
                    for fraction in (quality, probability):
                        if fraction is not None:
                            max_bits = max(max_bits, fraction.numerator.bit_length(),
                                           fraction.denominator.bit_length())

    # Explicit same-q,m inputs. No output cutoff or selected-success conditioning.
    examples = [
        ("two_present_inputs", 2, F(1),
         {F(1,5): F(1,2), F(4,5): F(1,2)}),
        ("three_present_inputs", 3, F(1),
         {F(1,5): F(1,2), F(4,5): F(1,2)}),
        ("three_inputs_with_absence", 3, F(4,5),
         {None: F(1,5), F(1,5): F(2,5), F(4,5): F(2,5)}),
    ]
    counter_rows, counter_distributions = [], []
    for name, arity, edge_c, original in examples:
        collapsed = compress_distribution(original)
        assert distribution_moments(original) == distribution_moments(collapsed)
        full = distribution_step((original,)*arity, edge_c)
        compressed = distribution_step((collapsed,)*arity, edge_c)
        assert distribution_moments(full) == distribution_moments(compressed)
        q, m = distribution_moments(full)
        for threshold in thresholds:
            a, b = tail(full, threshold), tail(compressed, threshold)
            counter_rows.append({"example": name, "arity": arity, "edge_c": str(edge_c),
                "q_output_exact": str(q), "m_output_exact": str(m),
                "tail_event_definition": TAIL_SEMANTICS,
                "full_records": "input quality records and current module records",
                "compressed_records": "input quality records forgotten; current module records retained",
                "threshold_c": str(threshold), "full_tail_exact": str(a),
                "compressed_tail_exact": str(b), "difference_exact": str(b-a),
                "full_tail": float(a), "compressed_tail": float(b),
                "difference": float(b-a)})
        counter_distributions.append({"example": name,
            "input_full": serialized_distribution(original),
            "input_compressed": serialized_distribution(collapsed),
            "output_full": serialized_distribution(full),
            "output_compressed": serialized_distribution(compressed)})

    write_csv("matched_moments.csv", summary_rows)
    write_csv("matched_tails.csv", tail_rows)
    write_csv("paper_effective_branch_separate.csv", separate_paper_rows)
    write_csv("same_moments_counterexamples.csv", counter_rows)
    ordering = check_paper_ordering_reversal()
    (HERE/"paper_ordering_interval.json").write_text(
        json.dumps(ordering, indent=2)+"\n", encoding="utf-8")
    (HERE/"exact_distributions.json").write_text(json.dumps(
        {"record_regimes": RECORD_REGIMES, "tail_event_definition": TAIL_SEMANTICS,
         "finite_tree_cases": saved, "counterexamples": counter_distributions},
        ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    nonzero = [r for r in tail_rows if r["difference_from_full_exact"] != "0"]
    recurrent = [r for r in nonzero if r["model"] == "compressed_children"]
    audit = {
        "protocol": "independent available-input/all-success-abort; no retries; rank-2 Bell; same perfect boundary",
        "record_regimes": RECORD_REGIMES,
        "tail_event_definition": TAIL_SEMANTICS,
        "arithmetic": "exact Fraction for every distribution/moment/tail; float only for separate paper scalar and display",
        "edge_c": list(map(str, edge_values)), "body_branches": [2,3],
        "depths": [1,2,3], "root_degrees": [3,4],
        "thresholds_concurrence": list(map(str, thresholds)),
        "finite_tree_cases": len(summary_rows), "tail_rows": len(tail_rows),
        "counterexample_rows": len(counter_rows),
        "exact_moment_equality_checks": 3*len(summary_rows),
        "maximum_full_support": max(r["full_support"] for r in summary_rows),
        "maximum_ordered_input_combinations": max(r["ordered_full_combinations"] for r in summary_rows),
        "maximum_fraction_integer_bits": max_bits,
        "tail_rows_differing_from_full": len(nonzero),
        "recursive_compression_tail_rows_differing": len(recurrent),
        "maximum_absolute_recursive_tail_error": max(abs(r["difference_from_full"]) for r in recurrent),
        "max_error_row": max(recurrent, key=lambda r: abs(r["difference_from_full"])),
        "paper_ordering_reversal_interval_check": "passed at depth 1 versus 3, both cavity and root",
        "runtime_seconds": time.perf_counter()-started,
        "limitations": "finite-depth exact comparison; information compression is not the paper's fractional-count approximation; no global causal attribution or phase claim",
    }
    (HERE/"audit.json").write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in audit.items()
                      if key != "max_error_row"}, indent=2))


if __name__ == "__main__":
    run()
