"""Finite-window CPU stress audit of the zero-quality scalar tree recursion.

This is an independent diagnostic, not a convergence or novelty proof.
Stable expm1 evaluation matters: the naive subtraction loses q after q0=1
at large b, falsely landing on the exact absorbing boundary q=0.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np


def step(q, b):
    with np.errstate(divide="ignore", invalid="raise", over="raise"):
        a = np.log1p(-q / 2)
        d = np.log1p(-q) - a
        return 2 * np.exp(b * a) * (-np.expm1(b * d))


def derivative(q, b):
    with np.errstate(divide="ignore", invalid="raise", over="raise"):
        return b * (2 * np.exp((b - 1) * np.log1p(-q))
                    - np.exp((b - 1) * np.log1p(-q / 2)))


def audit(branches, starts, burn, measure, dtype=np.float64):
    b = np.repeat(np.asarray(branches, dtype=dtype), len(starts))
    q0 = np.tile(np.asarray(starts, dtype=dtype), len(branches))
    q = q0.copy()
    minimum, maximum = float(q.min()), float(q.max())
    for _ in range(burn):
        q = step(q, b)
        minimum, maximum = min(minimum, float(q.min())), max(maximum, float(q.max()))
        if np.any(~np.isfinite(q)) or np.any((q < 0) | (q > 1)):
            raise RuntimeError("Unphysical/nonfinite orbit; no clipping allowed")
    samples = np.empty((measure, len(q)), dtype=dtype)
    for i in range(measure):
        samples[i] = q
        q = step(q, b)
        if np.any(~np.isfinite(q)) or np.any((q < 0) | (q > 1)):
            raise RuntimeError("Unphysical/nonfinite measurement orbit")
    minimum, maximum = min(minimum, float(samples.min())), max(maximum, float(samples.max()))
    periods = sorted(set(list(range(1, min(64, measure // 4) + 1)) +
                         [2 ** k for k in range(12) if 2 ** k <= measure // 4]))
    residuals = {p: np.max(np.abs(samples[p:] - samples[:-p]), axis=0) for p in periods}
    slopes = derivative(samples, b)
    with np.errstate(divide="ignore"):
        logs = np.log(np.abs(slopes))
    transverse_logs = np.log(b) + (b - 1) * np.log1p(-samples / 2)
    rows = []
    for j in range(len(q)):
        lam = float(np.mean(logs[:, j]))
        period = next((p for p in periods if residuals[p][j] <= 1e-10), 0)
        period_loose = next((p for p in periods if residuals[p][j] <= 1e-8), 0)
        classification = (f"period_{period}" if period else
                          "positive_lyapunov_nonperiodic_candidate" if lam > 1e-4 else
                          "unresolved_nonperiodic_or_long_transient")
        row = {
            "b": int(b[j]), "q0": float(q0[j]), "precision": np.dtype(dtype).name,
            "burn_in": burn, "measure": measure,
            "classification": classification, "period_at_1e-10": period,
            "period_at_1e-8": period_loose,
            "q_min": float(samples[:, j].min()), "q_max": float(samples[:, j].max()),
            "q_mean": float(samples[:, j].mean()), "q_std": float(samples[:, j].std()),
            "q_last": float(samples[-1, j]), "q_next": float(q[j]),
            "existence_lyapunov": lam,
            "lyapunov_first_half": float(np.mean(logs[:measure // 2, j])),
            "lyapunov_second_half": float(np.mean(logs[measure // 2:, j])),
            "transverse_log_growth_at_c1": float(transverse_logs[:, j].mean()),
            "c_local_estimate": float(np.exp(-transverse_logs[:, j].mean())),
            "zero_derivative_count": int(np.sum(slopes[:, j] == 0)),
            "zero_q_count": int(np.sum(samples[:, j] == 0)),
        }
        row.update({f"period_residual_{p}": float(residuals[p][j]) for p in periods})
        rows.append(row)
    return rows, {"q_min_all_steps": minimum, "q_max_all_steps": maximum,
                  "dtype_epsilon": float(np.finfo(dtype).eps), "periods_tested": periods}


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def high_precision_spotcheck(branches, burn, measure, dps=50):
    import mpmath as mp

    mp.mp.dps = dps
    rows = []
    for b in branches:
        q = mp.mpf(1)
        def mp_step(x):
            return 2 * ((1 - x / 2) ** b - (1 - x) ** b)
        for _ in range(burn):
            q = mp_step(q)
        samples = []
        logs = []
        transverse = []
        for _ in range(measure):
            samples.append(q)
            logs.append(mp.log(abs(b * (2 * (1 - q) ** (b - 1) - (1 - q / 2) ** (b - 1)))))
            transverse.append(mp.log(b) + (b - 1) * mp.log(1 - q / 2))
            q = mp_step(q)
        periods = sorted(set(list(range(1, 65)) + [128, 256, 512, 1024, 2048]))
        period = 0
        residual = None
        # Candidate screen is cheap; a detected period is checked on the full window.
        for p in periods:
            if max(abs(samples[-1-k] - samples[-1-k-p]) for k in range(min(128, measure-p))) > mp.mpf("1e-30"):
                continue
            r = max(abs(samples[i] - samples[i-p]) for i in range(p, measure))
            if r <= mp.mpf("1e-30"):
                period, residual = p, r
                break
        rows.append({"b": b, "q0": 1, "decimal_precision": dps,
                     "burn_in": burn, "measure": measure,
                     "period_at_1e-30": period,
                     "period_max_residual": str(residual) if residual is not None else "not_detected",
                     "existence_lyapunov": str(mp.fsum(logs) / measure),
                     "c_local_estimate": str(mp.exp(-mp.fsum(transverse) / measure)),
                     "q_min": str(min(samples)), "q_max": str(max(samples))})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-b", type=int, default=64)
    parser.add_argument("--burn", type=int, default=32768)
    parser.add_argument("--measure", type=int, default=8192)
    parser.add_argument("--high-precision", action="store_true")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "round3_large_b")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    starts = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    branches = list(range(2, args.max_b + 1))
    rows, diagnostics = audit(branches, starts, args.burn, args.measure)
    save_csv(args.out / "orbits_float64.csv", rows)
    reference = [r for r in rows if r["q0"] == 1.0]
    save_csv(args.out / "q0_one_summary.csv", reference)
    interesting = [r["b"] for r in reference if r["period_at_1e-10"] not in (1, 2)]
    spot_b = sorted(set([2, 3, 6, 10, args.max_b] + interesting[:4]))
    long_rows, long_diagnostics = audit(spot_b, [0.1, 1.0], args.burn, args.measure, np.longdouble)
    save_csv(args.out / "precision_spotcheck.csv", long_rows)
    if args.high_precision:
        mp_branches = [b for b in [11, 13, 14, 22, 57, 64] if b <= args.max_b]
        save_csv(args.out / "mpmath50_spotcheck.csv",
                 high_precision_spotcheck(mp_branches, args.burn, args.measure))
    counts = {}
    for row in reference:
        counts[row["classification"]] = counts.get(row["classification"], 0) + 1
    manifest = {
        "scope": "Finite-window zero-quality scalar recursion only; no global convergence or positive-quality basin claim.",
        "recursion": "f_b(q)=2*((1-q/2)^b-(1-q)^b)",
        "stable_evaluation": "2*exp(b*log1p(-q/2))*(-expm1(b*(log1p(-q)-log1p(-q/2))))",
        "derivative": "b*(2*(1-q)^(b-1)-(1-q/2)^(b-1))",
        "transverse": "ell_n(c)=b*c*(1-q_n/2)^(b-1); c_local=exp(-mean(log(ell_n(1))))",
        "branches": branches, "starts": starts, "burn_in": args.burn, "measure": args.measure,
        "period_max_residual_tolerance": 1e-10, "loose_tolerance": 1e-8,
        "periods_tested": diagnostics["periods_tested"],
        "period_zero_means": "No tested period certified numerically; not proof of chaos. All integers 1..64 and powers of two through measure/4 tested.",
        "chaos_label_criterion": "No tested period and finite-window existence Lyapunov >1e-4.",
        "float64_diagnostics": diagnostics, "longdouble_diagnostics": long_diagnostics,
        "precision_spotcheck_branches": spot_b, "precision_has_extra_bits": bool(np.finfo(np.longdouble).eps < np.finfo(np.float64).eps),
        "mpmath50_spotcheck": bool(args.high_precision),
        "q0_one_counts": counts, "runtime_seconds": time.perf_counter() - started,
        "python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(args.out), "q0_one_counts": counts, "interesting_b": interesting,
                      "runtime_seconds": manifest["runtime_seconds"], "precision_has_extra_bits": manifest["precision_has_extra_bits"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
