"""Reconstruct the independent persistence certificate from its saved basis.

This checker does not import or execute the certificate author's script.
"""
from fractions import Fraction as F
from math import comb
from pathlib import Path
import json
import sympy as s

OUT=Path(__file__).resolve().parent
q,t=s.symbols("q t", real=True)
report=json.loads((OUT/"persistence_certificate.json").read_text(encoding="utf-8"))
count=0
for case in report["cases"]:
    b=case["b"]
    c0=s.Rational(case["c_interval"][0])
    U=s.Rational(case["q_upper_after_one_small_m_step"])
    delta=s.Rational(case["delta"]); eta=s.Rational(case["eta"])
    gamma=s.Rational(case["two_step_m_multiplier_lower"])
    f=2*((1-q/2)**b-(1-q)**b)
    # Re-derive even contribution bound from the binomial expansion.
    ub=sum(2*s.binomial(b,2*j)*(delta/2)**(2*j) for j in range(1,b//2+1))
    assert ub==s.Rational(case["small_m_perturbation_bound"])<eta
    groups=[(g,U-eta-f) for g in case["capture_certificates"]]
    groups.append((case["two_step_growth_certificate"],
                   (b*c0)**2*((1-q/2)*(1-(f+eta)/2))**(b-1)-gamma))
    for g, target in groups:
        a,bb=map(s.Rational,g["interval"])
        degree=g["degree"]
        bern=list(map(F,g["coefficients"]))
        assert len(bern)==degree+1 and min(bern)>0
        power=[comb(degree,i)*sum(((-1)**(i-j)*comb(i,j)*bern[j]
                                  for j in range(i+1)),F(0)) for i in range(degree+1)]
        expected=s.Poly(s.expand(target.subs(q,a+(bb-a)*t)),t)
        assert [F(expected.nth(i)) for i in range(degree+1)]==power
        assert str(min(bern))==g["minimum"]
        count+=len(bern)
    a=b*c0/2**(b-1)
    assert 0<a<1
    assert a**3*delta==s.Rational(case["perfect_boundary_global_m_lower"])
    # Initial capture plus two interleaved growth chains protect each low run.
    assert gamma>1 and U<1 and delta<1
print(json.dumps({"independent_reconstruction":"passed",
                  "positive_rational_coefficients":count,
                  "cases":[x["b"] for x in report["cases"]]},indent=2))
