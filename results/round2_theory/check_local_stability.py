"""Local zero-mean stability, not a global phase-boundary estimator."""
from pathlib import Path
from math import exp, log, prod
import csv
import json
import sys

from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.stochastic_tree import moment_step


def availability_map(q, b):
    return 2*(1-q/2)**b - 2*(1-q)**b


def availability_derivative(q, b):
    return -b*(1-q/2)**(b-1) + 2*b*(1-q)**(b-1)


folder = Path(__file__).parent
scan = folder.parent / "round2_scan" / "finite_window_onsets.csv"
with scan.open(encoding="utf-8", newline="") as stream:
    existing = {int(r["b"]): r for r in csv.DictReader(stream)
                if r["protocol"] == "available_abort"}

rows = []
max_relative_error = 0.
for b in range(2, 11):
    q, history = 1., []
    for step in range(10000):
        q = availability_map(q, b)
        if step >= 9936:
            history.append(q)
    period = next(p for p in (1, 2, 4, 8, 16, 32)
                  if max(abs(history[j]-history[j-p])
                         for j in range(p, 64)) < 1e-12)
    orbit = history[-period:]
    assert period <= 2, "This output table expects fixed points or two-cycles."
    derivative = prod(availability_derivative(x, b) for x in orbit)
    assert abs(derivative) < 1
    local = exp(-log(b) - (b-1)/period * sum(log(1-x/2) for x in orbit))
    fixed_q = brentq(lambda x: availability_map(x, b)-x, 1e-9, 1.)
    fixed_local = 1/(b*(1-fixed_q/2)**(b-1))
    for factor in (.99, 1., 1.01):
        c = factor*local
        q_check, m_check = orbit[0], 1e-7
        for _ in range(period):
            q_check, m_check = moment_step(q_check, m_check, c, b)
        linear = (c*b)**period * prod((1-x/2)**(b-1) for x in orbit)
        relative = abs((m_check/1e-7)/linear-1)
        max_relative_error = max(max_relative_error, relative)
        assert relative < 1e-7
    onset = float(existing[b]["first_positive_c"])
    rows.append({
        "b": b, "degree_k": b+1, "zero_mean_orbit_period": period,
        "q_A": orbit[0], "q_B": orbit[1] if period == 2 else "",
        "availability_orbit_multiplier": derivative,
        "quality_local_instability_c": local,
        "zero_mean_fixed_q": fixed_q,
        "fixed_q_quality_candidate_c": fixed_local,
        "finite_window_first_positive_c": onset,
        "finite_window_minus_local_c": onset-local,
        "scope": "local transverse stability; not global phase threshold",
    })

output = folder / "local_stability.csv"
with output.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps({"rows": len(rows), "linear_response_checks": 27,
                  "max_relative_linear_response_error": max_relative_error,
                  "csv": str(output)}, indent=2))
