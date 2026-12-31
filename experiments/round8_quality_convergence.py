"""Full-herald quality tails with independent population repetitions.

The exact nonlinear law is approximated by resampling populations. Independent
runs quantify Monte Carlo variability, not finite-population bias. Sample-size
and depth checks, analytic q/m, exact shallow laws and threshold buffers are
reported separately; none of them certifies an unobserved tail as zero.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from fractions import Fraction as F
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.stochastic_tree import distribution_step, distribution_moments, moment_step_stable

CASES = [(3, "16/25"), (3, "67/100"), (3, "21/31"),
         (3, "7/10"), (5, "11/20"), (6, "11/20")]
DEPTHS = (1, 2, 3, 8, 16, 32, 64, 127, 128, 255, 256, 511, 512)
BUFFER = 2e-12


def thresholds(b, c_text, geometry):
    values = [F(1, 2), F(4, 5), F(9, 10), F(49, 50)]
    if c_text == "21/31" and b == 3:
        endpoint = F(62, 63) if geometry == "bulk" else F(312, 313)
        values += [endpoint - F(1, 1000), endpoint, endpoint + F(1, 1000)]
    return sorted(set(values))


def update(rng, present, quality, c, b):
    """Each output draws independent children from one empirical law.

    Empty inputs are bypassed. The all-success probability equals the entire
    stopped module's acceptance probability; no operation counts are inferred.
    tanh(sum(atanh)) avoids cancellation of small positive quality.
    """
    n = len(present)
    good = np.ones(n)
    bad = np.ones(n)
    odds = np.zeros(n)
    seen = np.zeros(n, dtype=bool)
    for _ in range(b):
        idx = rng.integers(0, n, size=n)
        live = present[idx]
        y = c * quality[idx]
        good *= np.where(live, (1 + y) / 2, 1)
        bad *= np.where(live, (1 - y) / 2, 1)
        odds += np.arctanh(np.where(live, y, 0))
        seen |= live
    probability = np.where(seen, good + bad, 0)
    if np.any(probability < -1e-15) or np.any(probability > 1 + 1e-15):
        raise AssertionError("Invalid quantum-instrument probability")
    success = rng.random(n) < probability
    return success, np.where(success, np.tanh(odds), 0)


def measurements(present, quality, b, c_text, geometry):
    metrics = {"q": float(present.mean()), "m": float(quality.mean())}
    for h in thresholds(b, c_text, geometry):
        hf = float(h)
        metrics[f"tail_ge_{h}"] = float(np.mean(present & (quality >= hf)))
        metrics[f"tail_above_buffer_{h}"] = float(np.mean(present & (quality >= hf + BUFFER)))
        metrics[f"near_threshold_{h}"] = float(np.mean(present & (np.abs(quality - hf) <= BUFFER)))
    return metrics


def run_one(job):
    b, c_text, population, rep, max_depth, seed = job
    c = float(F(c_text))
    streams = np.random.SeedSequence(seed).spawn(2)
    rng, root_rng = [np.random.default_rng(s) for s in streams]
    present = np.ones(population, dtype=bool)
    quality = np.ones(population)
    q = m = 1.0
    rows = []
    for depth in range(1, max_depth + 1):
        selected = depth in DEPTHS
        if selected:
            rp, rc = update(root_rng, present, quality, c, b + 1)
            rq, rm = moment_step_stable(q, m, c, b + 1)
            root_metrics = measurements(rp, rc, b, c_text, "root")
        present, quality = update(rng, present, quality, c, b)
        q, m = moment_step_stable(q, m, c, b)
        if selected:
            for geometry, metrics, eq, em in [
                ("bulk", measurements(present, quality, b, c_text, "bulk"), q, m),
                ("root", root_metrics, rq, rm),
            ]:
                for metric, value in metrics.items():
                    reference = float(eq) if metric == "q" else float(em) if metric == "m" else None
                    rows.append({"b": b, "c": c_text, "population": population,
                                 "replicate": rep, "depth": depth, "geometry": geometry,
                                 "metric": metric, "estimate": value,
                                 "analytic_moment_reference": reference})
    return rows


def exact_shallow():
    rows = []
    for b, c_text in CASES:
        c = F(c_text)
        dist = {F(1): F(1)}
        max_depth = 3 if b == 3 else 2
        for depth in range(1, max_depth + 1):
            oq, om = distribution_moments(dist)
            next_dist = distribution_step((dist,) * b, c)
            for geometry, d, count in [("bulk", next_dist, b),
                                       ("root", distribution_step((dist,) * (b + 1), c), b + 1)]:
                q, m = distribution_moments(d)
                # Exact primary expression, avoiding float numerical references.
                a = 1 - oq / 2
                x = c * om / 2
                assert q == (a + x)**count + (a - x)**count - 2 * (1 - oq)**count
                assert m == (a + x)**count - (a - x)**count
                assert sum(d.values()) == 1
                for metric, value in [("q", q), ("m", m)] + [
                    (f"tail_ge_{h}", sum((p for x, p in d.items() if x is not None and x >= h), F(0)))
                    for h in thresholds(b, c_text, geometry)
                ]:
                    rows.append({"b": b, "c": c_text, "depth": depth, "geometry": geometry,
                                 "metric": metric, "exact_fraction": str(value),
                                 "value": float(value), "support_atoms": len(d)})
            dist = next_dist
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(raw, exact):
    grouped = {}
    for row in raw:
        key = tuple(row[k] for k in ("b", "c", "population", "depth", "geometry", "metric"))
        grouped.setdefault(key, []).append(row)
    exact_lookup = {(r["b"], r["c"], r["depth"], r["geometry"], r["metric"]): r["value"] for r in exact}
    summaries = []
    for key, rows in sorted(grouped.items()):
        b, c, n, depth, geometry, metric = key
        values = np.array([r["estimate"] for r in rows])
        mean = float(values.mean())
        se = float(values.std(ddof=1) / np.sqrt(len(values)))
        half = float(t.ppf(.975, len(values) - 1) * se)
        all_zero = bool(np.all(values == 0))
        ref = rows[0]["analytic_moment_reference"]
        if ref is None:
            ref = exact_lookup.get((b, c, depth, geometry, metric))
        summaries.append({"b": b, "c": c, "population": n, "depth": depth,
                          "geometry": geometry, "metric": metric, "replicates": len(values),
                          "mean": mean, "between_run_se": se,
                          "t95_low": None if all_zero else mean-half,
                          "t95_high": None if all_zero else mean+half,
                          "reference": ref,
                          "mean_minus_reference": None if ref is None else mean-ref,
                          "all_runs_zero": all_zero,
                          "uncertainty_scope": "approximate between-run t interval; no population-bias or simultaneous-coverage guarantee"})
    by_size = {}
    for row in summaries:
        key = tuple(row[k] for k in ("b", "c", "depth", "geometry", "metric"))
        by_size.setdefault(key, []).append(row)
    checks = []
    for key, rows in sorted(by_size.items()):
        rows.sort(key=lambda r:r["population"])
        for a, z in zip(rows, rows[1:]):
            se = (a["between_run_se"]**2+z["between_run_se"]**2)**.5
            delta = z["mean"]-a["mean"]
            checks.append({**dict(zip(("b","c","depth","geometry","metric"), key)),
                           "population_small": a["population"], "population_large": z["population"],
                           "large_minus_small": delta, "combined_between_run_se": se,
                           "descriptive_delta_over_se": None if se == 0 else delta/se,
                           "is_proof_or_hypothesis_test": False})
    return summaries, checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    sizes = (8192,) if args.pilot else (8192, 32768, 131072)
    repetitions = 4 if args.pilot else 8
    max_depth = 128 if args.pilot else 512
    out = ROOT / "results" / "round8_quality_convergence" / ("pilot" if args.pilot else "main")
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    exact = exact_shallow()
    write_csv(out / "exact_shallow.csv", exact)
    jobs = []
    for ci, (b, c) in enumerate(CASES):
        for si, n in enumerate(sizes):
            for rep in range(repetitions):
                jobs.append((b,c,n,rep,max_depth,202612310800+ci*1000+si*100+rep))
    raw = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, job) for job in jobs]
        for i, future in enumerate(as_completed(futures), 1):
            raw.extend(future.result())
            if i % 8 == 0 or i == len(jobs):
                print(json.dumps({"jobs_completed":i,"jobs_total":len(jobs),
                                  "elapsed_seconds":round(time.perf_counter()-start,2)}),flush=True)
    raw.sort(key=lambda r: tuple(r[k] for k in ("b","c","population","replicate","depth","geometry","metric")))
    summary, comparisons = summarize(raw, exact)
    write_csv(out / "runs.csv", raw)
    write_csv(out / "summary.csv", summary)
    if comparisons:
        write_csv(out / "population_comparisons.csv", comparisons)
    audit = {"cases":CASES,"population_sizes":sizes,"replicates":repetitions,
             "maximum_depth":max_depth,"selected_depths":[d for d in DEPTHS if d<=max_depth],
             "root_degree":"b+1; applied to depth-(n-1) bulk children",
             "workers":args.workers,"raw_rows":len(raw),"summary_rows":len(summary),
             "exact_shallow_rows":len(exact),"comparison_buffer":BUFFER,
             "elapsed_seconds":time.perf_counter()-start,
             "uncertainty":"approximate between-run t intervals; no population-bias or simultaneous-coverage guarantee",
             "zero_tail_certified_from_absent_samples":False,
             "threshold_buffer_is_rigorous_roundoff_bound":False,
             "primary_metric":"full-herald conditional quality; absent outputs count zero probability",
             "gpu_used":False}
    (out / "audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(audit,indent=2),flush=True)


if __name__ == "__main__":
    main()
