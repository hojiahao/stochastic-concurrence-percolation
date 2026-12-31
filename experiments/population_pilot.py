"""Finite-depth distribution pilot with independent population repetitions.

No infinite-network threshold or tail confidence guarantee is inferred here.
Population sizes are varied because particles within a run are not independent
physical trees after resampling. Error bars use independent runs, not particles.
"""
from pathlib import Path
import csv
import json
import sys
import time

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.stochastic_tree import moment_step

OUT = ROOT / "results" / "stochastic_protocol_v1"


def update(rng, present, quality, c, b):
    n = len(present)
    indices = rng.integers(0, n, size=(b, n))
    exists = present[indices]
    branch_quality = c * quality[indices]
    count = exists.sum(axis=0)
    good = np.prod(np.where(exists, (1 + branch_quality) / 2, 1), axis=0)
    bad = np.prod(np.where(exists, (1 - branch_quality) / 2, 1), axis=0)
    probability = np.where(count > 0, good + bad, 0)
    success = rng.random(n) < probability
    output = np.divide(good - bad, good + bad)
    return success, np.where(success, output, 0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    raw = []
    seed = 2026123111
    sizes = (25000, 100000)
    repetitions = 8
    selected = (1, 2, 4, 8, 16, 32, 64)
    c_values = (0.74, 0.76, 0.8, 0.9)
    seeds = np.random.SeedSequence(seed).spawn(len(sizes) * repetitions * len(c_values))
    experiment = 0
    for n in sizes:
        for c in c_values:
            for rep in range(repetitions):
                rng = np.random.default_rng(seeds[experiment])
                experiment += 1
                present, quality = np.ones(n, dtype=bool), np.ones(n)
                q, m = 1.0, 1.0
                for depth in range(1, max(selected) + 1):
                    present, quality = update(rng, present, quality, c, 2)
                    q, m = moment_step(q, m, c, 2)
                    if depth in selected:
                        row = {"population": n, "c": c, "replicate": rep,
                               "cavity_depth": depth, "q": present.mean(),
                               "m": quality.mean(), "exact_q": q, "exact_m": m}
                        for fid in (0.85, 0.95, 0.99):
                            row[f"p_F_ge_{fid}"] = np.mean(present & (quality >= 2 * fid - 1))
                        raw.append(row)
    summaries = []
    for n in sizes:
        for c in c_values:
            for depth in selected:
                subset = [r for r in raw if r["population"] == n and r["c"] == c and r["cavity_depth"] == depth]
                for metric in ("q", "m", "p_F_ge_0.85", "p_F_ge_0.95", "p_F_ge_0.99"):
                    values = np.array([r[metric] for r in subset])
                    avg = float(values.mean())
                    se = float(values.std(ddof=1) / np.sqrt(repetitions))
                    halfwidth = float(t.ppf(0.975, repetitions - 1) * se)
                    reference = subset[0].get(f"exact_{metric}", None)
                    summaries.append({"population": n, "c": c, "cavity_depth": depth,
                        "metric": metric, "replicates": repetitions, "mean": avg,
                        "between_run_standard_error": se, "t95_low": avg - halfwidth,
                        "t95_high": avg + halfwidth, "exact_moment_reference": reference,
                        "all_runs_zero": bool((values == 0).all()),
                        "note": "between-run pilot interval; does not bound population bias or certify zero tail"})
    for filename, rows in (("population_pilot_runs.csv", raw), ("population_pilot_summary.csv", summaries)):
        with (OUT / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    audit = {"seed": seed, "populations": sizes, "replicates": repetitions,
             "c_values": c_values, "max_depth": max(selected),
             "elapsed_seconds": time.perf_counter() - started,
             "scope": "finite-depth distribution pilot; binary cavity only",
             "uncertainty": "between independent population runs; particle count is not independent-tree count; no bias guarantee"}
    (OUT / "population_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
