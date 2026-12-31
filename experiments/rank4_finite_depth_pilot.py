"""Finite-depth Werner-edge mean-substate diagnostics, never phase thresholds.

Each edge has Bell weights ((1+3w)/4,(1-w)/4,...). Independent children
start from distinct perfect terminal pairs. No state-dependent selection,
retries or extra input pairs. The nonlinear concurrence of the mean
substate is a LOWER BOUND on record-resolved expected concurrence.
"""
from pathlib import Path
import csv
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.bell_diagonal_tree import (probabilities_to_correlators,
    sequential_dejmps_mean_map, mean_map_iid)

OUT = ROOT / "results/quantum_upgrade_rank4"


def parity(a, b):
    return np.stack((a[0]*b[0]+a[2]*b[2], a[1]*b[1]+a[3]*b[3],
                     a[0]*b[2]+a[2]*b[0], a[1]*b[3]+a[3]*b[1]))


def stable_step(weights, w, branches, protocol):
    q = weights.sum(axis=0)
    if np.min(weights) < -1e-14 or np.max(q) > 1+1e-13:
        raise ArithmeticError("Unphysical Bell substate")
    # XOR convolution with a Werner edge has this positive convex form.
    incoming = w * weights + (1-w) * q / 4
    if protocol == "once_rotated_batch":
        incoming = incoming[[0,1,3,2]]
    active = np.zeros_like(weights)
    empty = np.ones_like(q)
    absent = np.maximum(0, 1-q)
    for _ in range(branches):
        if protocol == "repeated_dejmps":
            paired = parity(active[[0,1,3,2]], incoming[[0,1,3,2]])
        else:
            paired = parity(active, incoming)
        active = absent*active + empty*incoming + paired
        empty *= absent
    return active


def main():
    OUT.mkdir(exist_ok=True)
    grid = np.linspace(.84,1,65)
    protocols = ("ordinary_parity", "once_rotated_batch", "repeated_dejmps")
    rows = []
    checks = []
    # Compare one-step outputs against the independently matrix-checked module.
    for b in (3,5,6):
        p = np.array([.55,.2,.15,.1])
        for name in protocols:
            out = stable_step(p[:,None], np.array([.92]), b, name)[:,0]
            m = np.array(probabilities_to_correlators(p))
            post = (m[0],*(.92*m[1:]))
            if name == "repeated_dejmps":
                target = sequential_dejmps_mean_map([post]*b)
            else:
                if name == "once_rotated_batch":
                    post = (post[0],post[3],post[2],post[1])
                target = mean_map_iid(*post,b)
            err = max(abs(np.array(probabilities_to_correlators(out))-target))
            assert err < 2e-14
            checks.append(float(err))
    for b in (3,5,6):
        for name in protocols:
            p = np.zeros((4,len(grid)))
            p[0] = 1
            minimum = np.ones(len(grid))
            for n in range(1,2049):
                p = stable_step(p,grid,b,name)
                q = p.sum(axis=0)
                lower = np.maximum(0,2*p.max(axis=0)-q)
                if n >= 1025:
                    minimum = np.minimum(minimum,lower)
                if n not in (1,2,16,128,512,2048):
                    continue
                for i,w in enumerate(grid):
                    rows.append(dict(protocol=name,b=b,w=float(w),depth=n,
                        q=float(q[i]),mean_substate_concurrence_lower_bound=float(lower[i]),
                        max_bell_fraction_of_mean=float(p[:,i].max()/q[i]) if q[i]>0 else "",
                        p0=float(p[0,i]),p1=float(p[1,i]),p2=float(p[2,i]),p3=float(p[3,i]),
                        tail_window_lower_bound_min=float(minimum[i]) if n==2048 else ""))
    file = OUT / "werner_finite_depth.csv"
    with file.open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    anchors = [r for r in rows if r["depth"]==2048 and abs(r["w"]-.95)<1e-9]
    report = dict(scope="Finite-depth mean-state pilot, not critical thresholds or record-resolved tails",
        branches=[3,5,6],werner_grid=[.84,1,.0025],depths=[1,2,16,128,512,2048],
        protocol_definitions="ordinary parity batch; once-rotated original inputs; standard repeated binary DEJMPS, no output undo",
        max_kernel_check_error=max(checks),checks=len(checks),rows=len(rows),anchors_w095=anchors,
        limitations=["Concurrence of the mean substate lower-bounds expected conditional-state concurrence",
            "Zero lower bound does not prove separability of every heralded output",
            "Finite-depth positivity does not prove infinite-depth persistence",
            "No phase transition or threshold is inferred", "No originality claim from these diagnostics"])
    (OUT/"werner_pilot.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
