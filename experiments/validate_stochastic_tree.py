"""CPU validation of the DECLARED stochastic protocol, not a new threshold claim."""
from __future__ import annotations

import csv
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.stochastic_tree import (
    binary_nonzero_fixed_point, distribution_moments, distribution_step,
    independent_bell_tree, moment_step,
)

OUT = ROOT / "results" / "stochastic_protocol_v1"


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def exact_metrics(distribution, threshold):
    q, m = distribution_moments(distribution)
    return {
        "availability": float(q), "unconditional_mean_c": float(m),
        "conditional_mean_c": float(m / q) if q else None,
        "failure_probability": float(distribution.get(None, 0)),
        "qualified_probability": float(sum(
            (p for x, p in distribution.items() if x is not None and x >= threshold), F(0))),
    }


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    samples = 200000
    seed = 2026123107
    threshold = F(7, 10)  # F_min=.85 -> C_min=.70, fixed before simulation
    exact_rows, mc_rows, support_rows = [], [], []
    rng = np.random.default_rng(seed)
    worst_z = 0.0
    for c in (F(3, 5), F(3, 4), F(4, 5), F(9, 10)):
        cavity = {F(1): F(1)}
        q = m = F(1)
        for depth in (1, 2, 3):
            root = distribution_step((cavity,) * 3, c)
            assert sum(root.values()) == 1
            assert distribution_moments(root) == moment_step(q, m, c, 3)
            truth = exact_metrics(root, threshold)
            exact_rows.append({"c": float(c), "depth": depth,
                               "root_degree": 3, "c_min": float(threshold),
                               "support_size": len(root), **truth})
            for value, probability in root.items():
                support_rows.append({"c": float(c), "depth": depth,
                    "present": int(value is not None),
                    "concurrence_exact": "" if value is None else str(value),
                    "probability_exact": str(probability),
                    "concurrence": "" if value is None else float(value),
                    "probability": float(probability)})
            present, quality, error = independent_bell_tree(
                rng, samples, depth, float(c), 2, 3)
            observables = {
                "availability": present.astype(float),
                "unconditional_mean_c": quality,
                "qualified_probability": (present & (quality >= float(threshold) - 1e-13)).astype(float),
                "signed_bell_moment": present.astype(float) - 2 * error,
            }
            for name, values in observables.items():
                expected = truth["unconditional_mean_c"] if name == "signed_bell_moment" else truth[name]
                estimate = float(values.mean())
                stderr = float(values.std(ddof=1) / np.sqrt(samples))
                z = abs(estimate - expected) / stderr if stderr else 0.0
                worst_z = max(worst_z, z)
                mc_rows.append({"c": float(c), "depth": depth, "metric": name,
                    "samples": samples, "estimate": estimate, "exact": expected,
                    "mc_standard_error": stderr, "abs_z": z})
                assert abs(estimate - expected) <= 5 * stderr + 1e-12, (name, c, depth, z)
            cavity = distribution_step((cavity,) * 2, c)
            q, m = moment_step(q, m, c, 2)

    # A same-kernel counterexample: preserving first moments does not preserve tails.
    heterogeneous = {F(1, 5): F(1, 2), F(4, 5): F(1, 2)}
    conditional_mean = {F(1, 2): F(1)}
    tail_rows = []
    for label, child in (("full_distribution", heterogeneous),
                         ("conditional_mean_input", conditional_mean)):
        output = distribution_step((child,) * 2, F(1))
        assert distribution_moments(output) == (F(5, 8), F(1, 2))
        for c_min in (F(0), F(1, 2), F(4, 5), F(17, 20), F(9, 10), F(1)):
            tail_rows.append({"model": label, "c_min": float(c_min),
                              **exact_metrics(output, c_min)})

    # Finite-depth first moments; NOT a finite-size fit of new critical exponents.
    grid = np.linspace(0, 1, 501)
    q, m = np.ones_like(grid), np.ones_like(grid)
    selected_depths = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384}
    moment_rows = []
    for depth in range(1, max(selected_depths) + 1):
        q, m = moment_step(q, m, grid, 2)
        assert np.all(m >= -1e-13) and np.all(m <= q + 1e-13)
        if depth in selected_depths:
            rq, rm = moment_step(q, m, grid, 3)
            for j, c in enumerate(grid):
                moment_rows.append({"c": float(c), "cavity_depth": depth,
                    "cavity_q": q[j], "cavity_m": m[j],
                    "root_depth": depth + 1, "root_q": rq[j], "root_m": rm[j]})

    fixed_rows = []
    for c in (0.6, 0.74, 0.75, 0.751, 0.76, 0.8, 0.9):
        q, m = 1.0, 1.0
        for _ in range(100000):
            q, m = moment_step(q, m, c, 2)
        fixed = binary_nonzero_fixed_point(c)
        known_q, known_m = fixed if fixed else (2 / 3, 0)
        fixed_rows.append({"c": c, "iterations": 100000, "q": q, "m": m,
            "known_fitch_limit_q": known_q, "known_fitch_limit_m": known_m,
            "absolute_m_residual": abs(m - known_m)})
        if abs(c - 0.75) >= 0.001 - 1e-12:
            assert abs(m - known_m) < 1e-10

    for name, rows in (("exact_small_trees.csv", exact_rows),
                       ("monte_carlo_checks.csv", mc_rows),
                       ("exact_output_distributions.csv", support_rows),
                       ("same_kernel_tail_counterexample.csv", tail_rows),
                       ("finite_depth_moments.csv", moment_rows),
                       ("known_fitch_fixedpoint_checks.csv", fixed_rows)):
        write_csv(name, rows)
    manifest = {
        "protocol": "independent subtrees; available inputs only; singleton bypass; all-success purification; abort/discard on failure; no replenishment",
        "scope": "rank-2 Bell mixture; ideal swapping; ideal joint boundary; no finite-time or finite-memory claim",
        "known_prior_art": "binary moment dynamics and c=3/4 limit coincide with Fitch parsimony (Zhang et al. 2010; Roch and Wang 2021); not claimed new",
        "seed": seed, "samples_per_tree": samples, "small_tree_cases": len(exact_rows),
        "monte_carlo_comparisons": len(mc_rows), "max_abs_mc_z": worst_z,
        "float_boundary_tolerance": 1e-13,
        "exact_small_trees": "Python Fraction, no probability truncation",
        "elapsed_seconds": time.perf_counter() - started,
        "sha256": {},
    }
    for path in [Path(__file__), ROOT / "src" / "stochastic_tree.py", *OUT.glob("*.csv")]:
        manifest["sha256"][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "audit.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "sha256"}, indent=2))


if __name__ == "__main__":
    main()
