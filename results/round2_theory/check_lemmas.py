"""Independent checks against exact finite-output distributions; CPU only."""
from fractions import Fraction as F
from math import atanh, sqrt, tanh
from pathlib import Path
import csv
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.stochastic_tree import distribution_step, distribution_moments


def h2(x):
    return 2 * x / (1 + x * x)


def h3(x):
    return (3 * x + x**3) / (1 + 3 * x*x)


checks = {"support": 0, "maximum_atom": 0, "moment_tail_bounds": 0,
          "root_support": 0, "forbidden_tail": 0}
for c in (F(37, 50), F(19, 25), F(4, 5), F(9, 10)):
    dist = {F(1): F(1)}
    envelope = F(1)
    atom = F(1)
    for depth in range(1, 4):
        root = distribution_step((dist,) * 3, c)
        assert max(x for x in root if x is not None) == h3(c * envelope)
        checks["root_support"] += 1
        dist = distribution_step((dist,) * 2, c)
        atom = (1 + (c * envelope)**2) / 2 * atom**2
        envelope = h2(c * envelope)
        assert max(x for x in dist if x is not None) == envelope
        assert dist[envelope] == atom
        checks["support"] += 1
        checks["maximum_atom"] += 1
        q, m = distribution_moments(dist)
        for threshold in (F(7, 10), F(9, 10), F(49, 50)):
            prob = sum((p for x, p in dist.items()
                        if x is not None and x >= threshold), F(0))
            if threshold > envelope:
                assert prob == 0
                checks["forbidden_tail"] += 1
            elif threshold < envelope:
                lower = max(F(0), (m - threshold*q)/(envelope-threshold))
                upper = min(q, m/threshold)
                assert lower <= prob <= upper
                checks["moment_tail_bounds"] += 1

c, target = .8, .9
q = (2*c-1)/c
m = sqrt((2*c-1)*(4*c-3))/c**2
u = sqrt(2*c-1)/c
a = target
for _ in range(2):
    a = tanh(atanh(a)/2)/c
seed_lower = (m-a*q)/(u-a)
quality, lower = a, seed_lower
for _ in range(2):
    x = c*quality
    lower = (1+x*x)/2 * lower**2
    quality = h2(x)
assert abs(quality-target) < 1e-14
assert lower > 0

results = {
    "exact_checks": checks,
    "cavity_F95_asymptotic_lower_example_c0.8": {
        "amplification_layers": 2, "seed_quality": a,
        "seed_tail_lower": seed_lower, "final_tail_lower": lower,
    },
    "cavity_crossover_F": (1+2*sqrt(2)/3)/2,
    "root_degree3_crossover_F": (1+7*sqrt(2)/10)/2,
    "cavity_F99_threshold": 1/(1+sqrt(1-.98**2)),
    "note": "Exact finite checks do not establish originality or replace the written asymptotic proof.",
}
table_path = Path(__file__).with_name("quality_gate_conditions.csv")
with table_path.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=[
        "F_min", "concurrence_threshold", "cavity_support_threshold",
        "cavity_nonvanishing_threshold", "root_degree3_support_threshold",
        "root_degree3_nonvanishing_threshold", "condition",
    ])
    writer.writeheader()
    for fidelity in (.85, .95, .97, .98, .99, .995, .999):
        threshold = 2*fidelity-1
        cavity = 1/(1+sqrt(1-threshold**2))
        root = (1+tanh(atanh(threshold)/3)**2)/2
        writer.writerow({
            "F_min": fidelity, "concurrence_threshold": threshold,
            "cavity_support_threshold": cavity,
            "cavity_nonvanishing_threshold": max(.75, cavity),
            "root_degree3_support_threshold": root,
            "root_degree3_nonvanishing_threshold": max(.75, root),
            "condition": "c strictly greater; independent declared b=2 protocol; 0<c<1",
        })
results["quality_gate_table"] = str(table_path)
print(json.dumps(results, indent=2))
