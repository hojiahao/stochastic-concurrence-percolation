"""Finite-depth multi-start audit; no global convergence theorem is inferred.

Every (q,m) start is a realizable boundary distribution: an absent pair with
probability 1-q and a present rank-two Bell pair of quality m/q otherwise.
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

OUT = ROOT / "results" / "round3_basins_v2"


def unordered_pair_distance(first, second):
    """Best matching of two paired (q,m) states; parity is immaterial."""
    return min(np.max(np.abs(first-second)),
               np.max(np.abs(first-second[::-1])))


def save(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    example = np.array([[.5, .1], [.8, .3]])
    assert unordered_pair_distance(example, example[::-1]) == 0
    assert unordered_pair_distance(example, np.array([[.5, .3], [.8, .1]])) > .19
    with (ROOT / "results/round2_theory/local_stability.csv").open() as stream:
        locals_ = {int(r["b"]): float(r["quality_local_instability_c"])
                   for r in csv.DictReader(stream)}
    qs0 = (0.001, 0.01, 0.1, 0.3, 0.6, 0.9, 1.)
    cs0 = (1e-5, .001, .01, .1, .5, 1.)
    offsets = (-.02, -.005, -.001, -.00025, 0., .00025, .001, .005, .02)
    starts = [(q, q*quality) for q in qs0 for quality in cs0]
    depths = (8192, 32768, 65536)
    keep = 64
    rows, summaries = [], []
    for b in range(2, 11):
        cases = [(offset, q, m) for offset in offsets for q, m in starts]
        c = np.array([locals_[b]+offset for offset, _, _ in cases])
        q = np.array([qq for _, qq, _ in cases])
        m = np.array([mm for _, _, mm in cases])
        checkpoints = {}
        hq, hm = [], []
        for depth in range(1, depths[-1]+1):
            q, m = moment_step_stable(q, m, c, b)
            if depth in depths:
                checkpoints[depth] = (q.copy(), m.copy())
            if depth > depths[-1]-keep:
                hq.append(q.copy())
                hm.append(m.copy())
        qh, mh = np.array(hq), np.array(hm)
        if min(qh.min(), mh.min()) < -1e-12 or np.max(mh-qh) > 1e-12:
            raise ArithmeticError("left physical moment region")
        for j, (offset, q0, m0) in enumerate(cases):
            res1 = max(np.max(np.abs(np.diff(qh[:,j]))), np.max(np.abs(np.diff(mh[:,j]))))
            res2 = max(np.max(np.abs(qh[2:,j]-qh[:-2,j])), np.max(np.abs(mh[2:,j]-mh[:-2,j])))
            rows.append({"b": b, "c": c[j], "c_minus_local": offset,
                "q0": q0, "m0": m0, "final_depth": depths[-1],
                "q_min": qh[:,j].min(), "q_max": qh[:,j].max(),
                "m_min": mh[:,j].min(), "m_max": mh[:,j].max(),
                "q_phase0": qh[-2,j], "m_phase0": mh[-2,j],
                "q_phase1": qh[-1,j], "m_phase1": mh[-1,j],
                "residual_1": res1, "residual_2": res2,
                "m_depth8192": checkpoints[8192][1][j],
                "m_depth32768": checkpoints[32768][1][j],
                "m_depth65536": checkpoints[65536][1][j],
                "scope": "multi-start finite-depth evidence; not global convergence"})
        for offset in offsets:
            selected = [r for r in rows if r["b"] == b and r["c_minus_local"] == offset]
            spread = max(r["m_max"] for r in selected)-min(r["m_min"] for r in selected)
            coordinate_spread = max(
                max(r[key] for r in selected)-min(r[key] for r in selected)
                for key in ("q_min", "q_max", "m_min", "m_max"))
            # Keep each (q,m) point paired. Coordinate extrema alone cannot
            # distinguish cycles whose q and m phases are associated differently.
            pairs = [np.array([[r["q_phase0"], r["m_phase0"]],
                               [r["q_phase1"], r["m_phase1"]]]) for r in selected]
            phase_spread = max(unordered_pair_distance(first, second)
                               for i, first in enumerate(pairs)
                               for second in pairs[i+1:])
            summaries.append({"b": b, "c": locals_[b]+offset,
                "c_minus_local": offset, "starts": len(selected),
                "minimum_m_over_starts": min(r["m_min"] for r in selected),
                "maximum_m_over_starts": max(r["m_max"] for r in selected),
                "total_m_spread": spread,
                "coordinate_extrema_spread": coordinate_spread,
                "unordered_orbit_spread": phase_spread,
                "maximum_residual_2": max(r["residual_2"] for r in selected),
                "scope": "finite starts/depth; coexistence cannot be ruled out globally"})
        print("b", b, "complete", flush=True)
    save("multistart_runs.csv", rows)
    save("multistart_summary.csv", summaries)
    audit = {"branches": list(range(2,11)), "offsets": offsets,
        "starts_per_c": len(starts), "runs": len(rows), "checkpoints": depths,
        "q_initial": qs0, "conditional_quality_initial": cs0,
        "window": keep, "seconds": time.perf_counter()-started,
        "arithmetic": "NumPy float64, odd polynomial mean update",
        "orbit_distance": "maximum over initial-state pairs of minimum direct/swapped L-infinity distance between paired last-two (q,m) points; full-window F^2 residual reported separately",
        "scope": "numerical basin audit; zero initial quality and exact empty state excluded; no proof of global attraction or absence of other attractors"}
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
