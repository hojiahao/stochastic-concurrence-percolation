"""Exact six-input resource control for the declared rank-2 purification kernel.

Standard library only. Every input/path probability, quality and cost is Fraction.
No retries, quality-based selection, pruning or Monte Carlo. The five-input policy
precommits to ignoring labelled input 6. Both policies have six allocated slots.
The input law includes availability and the state conditioned on prior heralds.
The factor c describes the supplied post-series quality; series costs are outside
this parallel-module experiment and are not silently counted as purification.
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb
from pathlib import Path
import csv
import json
import time

OUT = Path(__file__).resolve().parent
METRICS = (
    "purification_operations", "inputs_touched", "destroyed_by_operations",
    "unused_discarded_after_abort", "output_pairs", "failed_module_with_inputs",
)
POLICIES = (("fixed_first_five", 5), ("all_six", 6))
THRESHOLDS = tuple(map(F, ("0", "1/2", "7/10", "4/5", "17/20", "9/10", "19/20")))


def add_term(distribution, key, value):
    if value:
        distribution[key] += value


@lru_cache(maxsize=None)
def ordered_module(labelled_inputs, c):
    """Enumerate first-failure records in the fixed labelled order.

    A failed operation destroys its target and accumulator. Later inputs are
    discarded without executing an operation. A successful operation destroys
    one target pair and retains one accumulator pair.
    """
    available = [c * x for x in labelled_inputs if x is not None]
    n = len(available)
    output = defaultdict(F)
    metrics = {name: F(0) for name in METRICS}
    if not n:
        output[None] = F(1)
        return dict(output), metrics, 1

    def terminal(weight, quality, operations, touched, destroyed, unused, failed):
        add_term(output, quality, weight)
        values = (operations, touched, destroyed, unused, quality is not None, failed)
        for name, value in zip(METRICS, values):
            metrics[name] += weight * value

    accumulator, reach = available[0], F(1)
    records = 1  # The final all-success record; impossible fail records excluded.
    for index, fresh in enumerate(available[1:], start=1):
        success = (1 + accumulator * fresh) / 2
        failure_weight = reach * (1 - success)
        if failure_weight:
            terminal(failure_weight, None, index, index + 1,
                     index + 1, n - index - 1, True)
            records += 1
        reach *= success
        accumulator = (accumulator + fresh) / (1 + accumulator * fresh)
    terminal(reach, accumulator, n - 1, n, n - 1, 0, False)
    assert sum(output.values(), F(0)) == 1
    assert metrics["inputs_touched"] == metrics["purification_operations"] + 1
    assert metrics["destroyed_by_operations"] == (
        metrics["purification_operations"] + metrics["failed_module_with_inputs"])
    assert metrics["output_pairs"] + metrics["destroyed_by_operations"] + metrics["unused_discarded_after_abort"] == n
    return dict(output), metrics, records


def moments(distribution):
    return (sum((p for x, p in distribution.items() if x is not None), F(0)),
            sum((p*x for x, p in distribution.items() if x is not None), F(0)))


def tail(distribution, h):
    return sum((p for x, p in distribution.items() if x is not None and x >= h), F(0))


def expected_moments(q, m, c, arity):
    ap, am = 1-q/2+c*m/2, 1-q/2-c*m/2
    return ap**arity+am**arity-2*(1-q)**arity, ap**arity-am**arity


def expected_operations(q, m, c, arity):
    """Independent prefix-survival calculation, including missing inputs."""
    if not q:
        return F(0)
    y = c*m/q
    total = F(0)
    for n in range(2, arity+1):
        probability_n = comb(arity, n)*q**n*(1-q)**(arity-n)
        # Operation j starts iff the preceding j-input merge has survived.
        prefix_sum = sum((((1+y)**j+(1-y)**j)/2**j for j in range(1, n)), F(0))
        total += probability_n*prefix_sum
    return total


def shared_six_inputs(distribution, c):
    """Both policies evaluated on every identical six-input configuration."""
    assert sum(distribution.values(), F(0)) == 1
    q, m = moments(distribution)
    results = {}
    for name, arity in POLICIES:
        results[name] = {
            "output": defaultdict(F), "metrics": {key: F(0) for key in METRICS},
            "available_allocated_inputs": F(0), "selected_available_inputs": F(0),
            "preignored_available_inputs": F(0), "positive_terminal_records": 0,
        }
    combinations = 0
    for entries in product(distribution.items(), repeat=6):
        inputs = tuple(x for x, _ in entries)
        weight = F(1)
        for _, probability in entries:
            weight *= probability
        if not weight:
            continue
        combinations += 1
        available_all = sum(x is not None for x in inputs)
        for name, arity in POLICIES:
            state = results[name]
            output, metrics, records = ordered_module(inputs[:arity], c)
            for x, probability in output.items():
                add_term(state["output"], x, weight*probability)
            for key, value in metrics.items():
                state["metrics"][key] += weight*value
            selected = sum(x is not None for x in inputs[:arity])
            state["available_allocated_inputs"] += weight*available_all
            state["selected_available_inputs"] += weight*selected
            state["preignored_available_inputs"] += weight*(available_all-selected)
            state["positive_terminal_records"] += records
    for name, arity in POLICIES:
        result = results[name]
        assert sum(result["output"].values(), F(0)) == 1
        assert moments(result["output"]) == expected_moments(q, m, c, arity)
        assert result["metrics"]["purification_operations"] == expected_operations(q, m, c, arity)
        assert result["available_allocated_inputs"] == 6*q
        assert result["selected_available_inputs"] == arity*q
        assert result["preignored_available_inputs"] == (6-arity)*q
        assert result["available_allocated_inputs"] == (
            result["preignored_available_inputs"]
            + result["metrics"]["output_pairs"]
            + result["metrics"]["destroyed_by_operations"]
            + result["metrics"]["unused_discarded_after_abort"])
    q5, m5 = moments(results["fixed_first_five"]["output"])
    _, m6 = moments(results["all_six"]["output"])
    assert (results["all_six"]["metrics"]["purification_operations"]
            - results["fixed_first_five"]["metrics"]["purification_operations"]) == q*q5
    terms = {"existing_output_consumption": -q*m5/2,
             "new_input_joint_success_contribution": c*m*q5/2,
             "empty_previous_batch_rescue": c*m*(1-q)**5}
    assert sum(terms.values(), F(0)) == m6-m5
    return results, terms, combinations


def self_checks():
    output, cost, _ = ordered_module((None,)*6, F(1))
    assert output == {None: F(1)} and not any(cost.values())
    output, cost, _ = ordered_module((F(1),)*6, F(1))
    assert output == {F(1): F(1)}
    assert cost["purification_operations"] == 5 and cost["inputs_touched"] == 6
    assert cost["destroyed_by_operations"] == 5 and not cost["unused_discarded_after_abort"]
    output, cost, _ = ordered_module((F(0),)*6, F(1))
    assert output == {None: F(31,32), F(0): F(1,32)}
    assert cost["purification_operations"] == F(31,16)
    assert cost["inputs_touched"] == F(47,16)
    assert cost["destroyed_by_operations"] == F(93,32)
    assert cost["unused_discarded_after_abort"] == F(49,16)
    assert tail(output, F(0)) == F(1,32)  # Present separable is not absent.
    fifth, _, _ = ordered_module((None,)*5, F(4,5))
    sixth, cost, _ = ordered_module((None,)*5+(F(3,5),), F(4,5))
    assert fifth == {None: F(1)} and sixth == {F(12,25): F(1)}
    assert cost["purification_operations"] == 0 and cost["inputs_touched"] == 1


def distribution_json(distribution):
    return [{"conditional_concurrence": None if x is None else str(x), "probability": str(p)}
            for x, p in sorted(distribution.items(), key=lambda item: (item[0] is not None, item[0] or F(0)))]


def exact_and_decimal(name, value):
    return {name+"_exact": str(value), name: float(value)}


def save_csv(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run():
    start = time.perf_counter()
    self_checks()
    spectra = {
        "point_half": {F(1,2): F(1)},
        "low_high": {F(1,5): F(1,2), F(4,5): F(1,2)},
        "zero_two_thirds": {F(0): F(1,4), F(2,3): F(3,4)},
    }
    configurations = (("sparse", F(1,10), F(1)), ("mid", F(1,2), F(4,5)),
                      ("dense", F(9,10), F(1)), ("all_present", F(1), F(1)))
    metrics_rows, tail_rows, delta_rows, spectrum_rows, detail = [], [], [], [], []
    cached_group = {}
    max_combinations = total_combinations = terminal_records = 0
    for group, q, c in configurations:
        cached_group[group] = {}
        for spectrum_name, spectrum in spectra.items():
            distribution = {x: q*p for x, p in spectrum.items()}
            if q < 1:
                distribution[None] = 1-q
            qi, mi = moments(distribution)
            assert qi == q and mi == q/2
            results, terms, combinations = shared_six_inputs(distribution, c)
            max_combinations = max(max_combinations, combinations)
            total_combinations += combinations
            cached_group[group][spectrum_name] = results
            label = {"group": group, "spectrum": spectrum_name, "input_q": str(q),
                     "input_m": str(mi), "series_quality_factor_c": str(c),
                     "allocated_input_slots": 6}
            for policy, arity in POLICIES:
                result = results[policy]
                qo, mo = moments(result["output"])
                row = {**label, "policy": policy, "selected_labels": "1-5" if arity == 5 else "1-6"}
                values = {"output_q": qo, "output_m": mo,
                          "available_allocated_inputs": result["available_allocated_inputs"],
                          "selected_available_inputs": result["selected_available_inputs"],
                          "preignored_available_inputs": result["preignored_available_inputs"],
                          **result["metrics"]}
                for key, value in values.items():
                    row.update(exact_and_decimal(key, value))
                metrics_rows.append(row)
                terminal_records += result["positive_terminal_records"]
                for h in THRESHOLDS:
                    tail_rows.append({**label, "policy": policy, "threshold_h": str(h),
                        "tail_event": "present and C(rho conditioned on full retained herald records) >= h",
                        **exact_and_decimal("tail_probability", tail(result["output"], h))})
            q5, m5 = moments(results["fixed_first_five"]["output"])
            q6, m6 = moments(results["all_six"]["output"])
            delta_row = {**label, **exact_and_decimal("m6_minus_m5", m6-m5),
                         **exact_and_decimal("q6_minus_q5", q6-q5)}
            for key, value in terms.items():
                delta_row.update(exact_and_decimal(key, value))
            delta_row.update(exact_and_decimal("operations_six_minus_five",
                results["all_six"]["metrics"]["purification_operations"]
                - results["fixed_first_five"]["metrics"]["purification_operations"]))
            delta_rows.append(delta_row)
            detail.append({**label, "input_distribution": distribution_json(distribution),
                           "output_distributions": {policy: distribution_json(results[policy]["output"])
                                                    for policy, _ in POLICIES}})
        point = cached_group[group]["point_half"]
        for spectrum_name in ("low_high", "zero_two_thirds"):
            alternate = cached_group[group][spectrum_name]
            for policy, _ in POLICIES:
                assert moments(point[policy]["output"]) == moments(alternate[policy]["output"])
                assert point[policy]["metrics"] == alternate[policy]["metrics"]
                for h in THRESHOLDS:
                    a, z = tail(point[policy]["output"], h), tail(alternate[policy]["output"], h)
                    spectrum_rows.append({"group": group, "policy": policy,
                        "reference_spectrum": "point_half", "alternate_spectrum": spectrum_name,
                        "input_q": str(q), "input_m": str(q/2), "series_quality_factor_c": str(c),
                        "threshold_h": str(h), "all_mean_resource_metrics_exactly_equal": True,
                        **exact_and_decimal("point_tail", a), **exact_and_decimal("alternate_tail", z),
                        **exact_and_decimal("alternate_minus_point_tail", z-a)})
    assert any(F(row["m6_minus_m5_exact"]) > 0 for row in delta_rows)
    assert any(F(row["m6_minus_m5_exact"]) < 0 for row in delta_rows)
    differing = [row for row in spectrum_rows if F(row["alternate_minus_point_tail_exact"]) != 0]
    assert differing
    assert any(F(row["alternate_minus_point_tail_exact"]) > 0 for row in differing)
    assert any(F(row["alternate_minus_point_tail_exact"]) < 0 for row in differing)
    save_csv("resource_metrics.csv", metrics_rows)
    save_csv("quality_tails.csv", tail_rows)
    save_csv("six_minus_five.csv", delta_rows)
    save_csv("same_moment_spectra.csv", spectrum_rows)
    report = {
        "scope": "local mechanism diagnostic, not originality, optimality, whole-tree causality or equal gate budget",
        "protocol": "six fixed labelled independent inputs; fixed first five versus all six; skip absent; abort entire module at first failed purification; discard unvisited selected inputs; no retry",
        "cost_scope": "parallel module only; supplied input quality is c*C; no preceding swapping, generation, time or classical communication costs claimed",
        "resource_semantics": "six allocated input positions, not six guaranteed present pairs; unused sixth is ignored, not counted as destroyed; later selected pairs discarded after abort are never counted as executed operations",
        "information_semantics": "qualities are conditional density-matrix concurrences given retained herald records, not hidden Bell-error labels",
        "arithmetic": "exact Fraction for all enumerations and checks",
        "cases": len(detail), "policy_cases": len(metrics_rows),
        "total_six_input_configurations": total_combinations,
        "max_configurations_per_case": max_combinations,
        "positive_input_configuration_and_terminal_paths_both_policies": terminal_records,
        "quality_tail_rows": len(tail_rows), "same_moment_tail_rows": len(spectrum_rows),
        "same_moment_tail_rows_differing": len(differing),
        "max_same_moment_tail_difference": max(abs(F(row["alternate_minus_point_tail_exact"])) for row in differing),
        "same_moment_resource_comparisons": len(configurations)*2*len(POLICIES),
        "checks": "empty/perfect/separable first-failure cost/sixth-only bypass; analytic moment and prefix-cost formulas; resource conservation; signed branch effect; exact spectrum-independent mean costs",
        "runtime_seconds": time.perf_counter()-start,
    }
    report["max_same_moment_tail_difference"] = str(report["max_same_moment_tail_difference"])
    (OUT/"audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    (OUT/"exact_distributions.json").write_text(json.dumps(detail, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
