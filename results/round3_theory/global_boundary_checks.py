"""Exact certificates for the declared stochastic module, not the paper's unique model.

Run with Python + SymPy. All positivity assertions use exact rational arithmetic.
The finite ternary-channel enumeration independently checks the information embedding.
"""
from itertools import product
from math import log
from pathlib import Path
import json
import sympy as s

OUT = Path(__file__).resolve().parent
q, z, t = s.symbols("q z t", real=True)
c0 = s.Rational(16, 25)
rho = s.Rational(199, 200)
lo, hi = s.Rational(12, 25), s.Rational(18, 25)
A = 1 - q / 2
f = 3*q - s.Rational(9, 2)*q*q + s.Rational(7, 4)*q**3


def bernstein(poly, variable, left, right):
    p = s.Poly(s.expand(poly.subs(variable, left + (right-left)*t)), t)
    n = p.degree()
    coeff = [s.factor(sum(p.nth(i)*s.binomial(j, i)/s.binomial(n, i)
                         for i in range(j+1))) for j in range(n+1)]
    reconstructed = sum(coeff[j]*s.binomial(n, j)*t**j*(1-t)**(n-j)
                        for j in range(n+1))
    assert s.expand(p.as_expr()-reconstructed) == 0
    assert all(v > 0 for v in coeff)
    return [str(v) for v in coeff]


Q = f + s.Rational(3, 2)*A*c0*c0*q*q*z
upper_gap = s.expand(hi - Q.subs(z, 1))
intervals = [(0, s.Rational(1, 2)), (s.Rational(1, 2), s.Rational(5, 8)),
             (s.Rational(5, 8), s.Rational(3, 4)), (s.Rational(3, 4), 1)]
upper_cert = [{"interval": [str(a), str(b)],
               "coefficients": bernstein(upper_gap, q, a, b)} for a,b in intervals]
growth = s.factor((f/q).subs(q, lo))
assert growth == s.Rational(777, 625)
assert s.diff(f, q, 2).subs(q, hi) < 0
assert min(f.subs(q, lo), f.subs(q, hi)) > lo

# For fixed q,m, the ratio V'/V increases with x=c^2.
x, k, ell, d, ff = s.symbols("x k ell d ff", nonnegative=True)
ratio = x*q*(k+ell*x)**2/(ff+d*x)
deriv = q*(k+ell*x)*(ff*(k+3*ell*x)+2*d*ell*x*x)/(ff+d*x)**2
assert s.factor(s.diff(ratio, x)-deriv) == 0

D = s.cancel((rho*Q-q*c0*c0*(3*A*A+c0*c0*q*q*z/4)**2)/q)
assert s.factor(s.diff(D, z, 2)) == -c0**6*q**4/8
contraction_cert = {str(zi): bernstein(D.subs(z, zi), q, lo, hi)
                    for zi in (0, 1)}

# Enumerate the classical ternary channel used only as an algebraic embedding.
def kappa(r):
    def xlogx(v):
        return 0.0 if v == 0 else v*log(v)
    return (xlogx(1+r)+xlogx(1-r))/2


enum_count = 0
max_moment_error = 0.0
max_information_excess = -1.0
for b in (2, 3, 4, 6):
    for qq, mm, cc in ((s.Rational(3, 5), s.Rational(2, 5), s.Rational(16, 25)),
                       (s.Rational(1, 3), s.Rational(1, 20), s.Rational(1, 2)),
                       (s.Integer(1), s.Integer(1), s.Rational(3, 4))):
        probabilities = {-1:(qq-cc*mm)/2, 0:1-qq, 1:(qq+cc*mm)/2}
        plus = minus = s.Integer(0)
        for seq in product((-1, 0, 1), repeat=b):
            nonzero = set(seq)-{0}
            if len(nonzero) != 1:
                continue
            prob = s.prod(probabilities[v] for v in seq)
            if 1 in nonzero:
                plus += prob
            else:
                minus += prob
        expected_q = (1-qq/2+cc*mm/2)**b+(1-qq/2-cc*mm/2)**b-2*(1-qq)**b
        expected_m = (1-qq/2+cc*mm/2)**b-(1-qq/2-cc*mm/2)**b
        assert s.factor(plus+minus-expected_q) == 0
        assert s.factor(plus-minus-expected_m) == 0
        qn, mn = float(expected_q), float(expected_m)
        output_information = qn*kappa(mn/qn) if qn else 0
        input_information = float(qq)*kappa(float(mm/qq))
        excess = output_information-b*float(cc)**2*input_information
        assert excess < 1e-13
        max_information_excess = max(max_information_excess, excess)
        enum_count += 1

report = {
    "model": "available-input/all-success-abort; independent child modules",
    "global_b3_forbidden": "0 <= c <= 16/25",
    "eventual_q_strip": [str(lo), str(hi)],
    "V": "m^2/q",
    "contraction_factor": str(rho),
    "upper_strip_certificates": upper_cert,
    "low_q_growth_factor": str(growth),
    "f_strip_endpoints": [str(f.subs(q, lo)), str(f.subs(q, hi))],
    "V_contraction_certificates": contraction_cert,
    "general_information_bound": "b*c^2 <= 1 => m_n -> 0, including equality",
    "exact_ternary_enumerations": enum_count,
    "maximum_numerical_information_inequality_excess": max_information_excess,
    "scope": "Global extinction certificate, not the exact global threshold; novelty unassessed."
}
(OUT/"global_boundary_certificate.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
print(json.dumps({"exact_certificates": "passed", "ternary_enumerations": enum_count,
                  "global_b3_forbidden": report["global_b3_forbidden"],
                  "contraction_factor": str(rho)}, indent=2))
