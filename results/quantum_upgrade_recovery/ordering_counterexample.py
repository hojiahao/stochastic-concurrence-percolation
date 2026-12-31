"""Exact counterexamples to naive FOSD iteration for presence-aware kernels."""
from __future__ import annotations

from fractions import Fraction as F
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.stochastic_tree import distribution_step, distribution_moments, moment_step
from src.protocol_variants import combine_distributions


def frac(x):
    return {"rational": str(x), "decimal": float(x)}


def tail(law, h):
    return sum((p for x, p in law.items() if x is not None and x >= h), F(0))


def encoded(law):
    return {"absent" if x is None else str(x): str(p) for x, p in law.items()}


def main():
    # abs < present zero < positive quality is the proposed ordered state space.
    good = {F(1, 2): F(1)}
    absent = {None: F(1)}
    present_zero = {F(0): F(1)}
    lower = combine_distributions(good, absent)
    upper = combine_distributions(good, present_zero)
    assert tail(lower, F(1, 4)) == 1
    assert tail(upper, F(1, 4)) == F(1, 2)

    # IID counterexample for the actual six-input abort operator at c=267/500.
    # Input mu <=st nu because only absent mass is moved to present C=0.
    mu = {None: F(1, 2), F(1): F(1, 2)}
    nu = {F(0): F(1, 2), F(1): F(1, 2)}
    b, c = 6, F(267, 500)
    out_mu = distribution_step((mu,) * b, c)
    out_nu = distribution_step((nu,) * b, c)
    q_mu, m_mu = distribution_moments(out_mu)
    q_nu, m_nu = distribution_moments(out_nu)
    assert (q_mu, m_mu) == moment_step(F(1, 2), F(1, 2), c, b)
    assert (q_nu, m_nu) == moment_step(F(1), F(1, 2), c, b)
    assert m_mu > m_nu
    h = F(1, 2)
    assert tail(out_mu, h) > tail(out_nu, h)

    # A nondegenerate version replaces absence with C=1/1000, not exactly zero.
    nu_positive = {F(1, 1000): F(1, 2), F(1): F(1, 2)}
    out_positive = distribution_step((nu_positive,) * b, c)
    assert distribution_moments(out_positive)[1] < m_mu
    assert tail(out_positive, h) < tail(out_mu, h)

    # Check the periodic-comb branching factor at kappa=3/2.
    depths = list(range(1, b)) + [b - 1]
    weighted_ports = sum((c * F(2, 3) ** d for d in depths), F(0))
    assert weighted_ports == c * (2 - F(2, 3) ** (b - 1))
    assert weighted_ports == F(20203, 20250) < 1
    result = {
        "all_checks_passed": True,
        "binary_coordinate_example": {
            "lower_input": "absent", "upper_input": "present C=0",
            "fixed_other_input": "C=1/2",
            "output_lower": encoded(lower), "output_upper": encoded(upper),
            "quality_threshold": "1/4", "tails": ["1", "1/2"],
        },
        "b6_iid_example": {
            "branches": b, "edge_c": str(c),
            "mu": encoded(mu), "nu": encoded(nu),
            "out_mu_q": frac(q_mu), "out_mu_m": frac(m_mu),
            "out_nu_q": frac(q_nu), "out_nu_m": frac(m_nu),
            "threshold": str(h),
            "out_mu_tail": frac(tail(out_mu, h)),
            "out_nu_tail": frac(tail(out_nu, h)),
            "nondegenerate_nu": encoded(nu_positive),
            "nondegenerate_out_m": frac(distribution_moments(out_positive)[1]),
            "nondegenerate_out_tail": frac(tail(out_positive, h)),
        },
        "roch_comb_check": {
            "port_depths": depths,
            "port_weight_at_kappa_3_over_2": frac(weighted_ports),
            "c_lin": str(1 / (2 - F(2, 3) ** (b - 1))),
        },
    }
    target = Path(__file__).with_suffix(".json")
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
