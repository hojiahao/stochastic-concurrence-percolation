"""Deterministic finite-depth comparison of declared stochastic tree protocols.

This is not an infinite-depth phase classification. Depth, positive-mean floor,
grid resolution, parity dependence and residuals are all saved explicitly.
"""
from pathlib import Path
import csv
import json
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.stochastic_tree import moment_step_stable
from src.protocol_variants import sequential_moment_step, required_moment_step

OUT = ROOT / "results" / "round2_scan"
STEPS = {
    "available_abort": moment_step_stable,
    "sequential_recovery": sequential_moment_step,
    "all_required": required_moment_step,
    "fixed_binary_cap": lambda q, m, c, b: moment_step_stable(q, m, c, 2),
}


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    c = np.arange(100, 1001, 2, dtype=float) / 1000
    checkpoints = (64, 256, 1024, 4096, 8192)
    window = 128
    floor = 1e-6
    rows, summary, onsets = [], [], []
    max_region_error = 0.
    for name, step in STEPS.items():
        for b in range(2, 11):
            q, m = np.ones_like(c), np.ones_like(c)
            history_q, history_m = [], []
            for depth in range(1, max(checkpoints)+1):
                q, m = step(q, m, c, b)
                if depth in checkpoints:
                    rows.extend({"protocol": name, "b": b, "degree_k": b+1,
                                 "c": float(x), "cavity_depth": depth,
                                 "q": float(qq), "m": float(mm)}
                                for x, qq, mm in zip(c, q, m))
                if depth > max(checkpoints)-window:
                    history_q.append(q.copy())
                    history_m.append(m.copy())
            qs, ms = np.array(history_q), np.array(history_m)
            region_error = max(float(np.max(-qs)), float(np.max(qs-1)),
                               float(np.max(-ms)), float(np.max(ms-qs)), 0.)
            max_region_error = max(max_region_error, region_error)
            if region_error > 1e-12:
                raise ArithmeticError((name, b, region_error))
            residual_1 = np.maximum(np.max(np.abs(np.diff(qs, axis=0)), axis=0),
                                    np.max(np.abs(np.diff(ms, axis=0)), axis=0))
            residual_2 = np.maximum(np.max(np.abs(qs[2:]-qs[:-2]), axis=0),
                                    np.max(np.abs(ms[2:]-ms[:-2]), axis=0))
            m_min, m_max = ms.min(axis=0), ms.max(axis=0)
            for i, x in enumerate(c):
                summary.append({"protocol": name, "b": b, "degree_k": b+1,
                    "c": float(x), "depth": max(checkpoints), "window": window,
                    "q_min": float(qs[:, i].min()), "q_max": float(qs[:, i].max()),
                    "m_min": float(m_min[i]), "m_max": float(m_max[i]),
                    "residual_1": float(residual_1[i]),
                    "residual_2": float(residual_2[i]),
                    "finite_window_positive": bool(m_min[i] > floor),
                    "scope": "finite depth, not certified infinite-depth transition"})
            active = np.flatnonzero(m_min > floor)
            first = int(active[0]) if len(active) else None
            onsets.append({"protocol": name, "b": b, "degree_k": b+1,
                "depth": max(checkpoints), "window": window, "mean_floor": floor,
                "grid_step": .002,
                "first_positive_c": float(c[first]) if first is not None else None,
                "previous_grid_c": float(c[first-1]) if first and first > 0 else None,
                "positive_grid_count": len(active),
                "scope": "finite-window positivity onset; not an asymptotic threshold"})
            print(name, b, onsets[-1]["first_positive_c"], flush=True)
    write_csv("finite_depth_curves.csv", rows)
    write_csv("last_window_diagnostics.csv", summary)
    write_csv("finite_window_onsets.csv", onsets)
    audit = {"depth": max(checkpoints), "last_window": window,
             "c_grid": {"start": .1, "stop": 1., "step": .002, "size": len(c)},
             "branches": list(range(2, 11)), "mean_floor": floor,
             "checkpoint_rows": len(rows), "summary_rows": len(summary),
             "max_physical_region_violation": max_region_error,
             "seconds": time.perf_counter()-start,
             "budget": "same physical input branches; no fresh generation/retries",
             "fixed_binary_cap": "uses fixed two labelled branches, ignores others",
             "uncertainty": "deterministic numerical iteration, no sampling error; finite-depth and discretization error are not bounded",
             "scope": "independent subtrees and ideal operations; no theorem of general global convergence"}
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
