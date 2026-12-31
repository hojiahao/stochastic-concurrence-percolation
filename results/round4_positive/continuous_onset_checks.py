"""Exact near-critical upper bound for the declared b=3 protocol.

Uses the independently audited critical Lyapunov certificate as a lemma,
then checks a parameter-uniform capture interval and rational derivative bounds.
No floating-point sampling is used to establish the inequalities.
"""
from itertools import product
from pathlib import Path
import json
import sympy as s

OUT = Path(__file__).resolve().parent
q, t, x, z = s.symbols("q t x z", real=True)
cs, cb = s.Rational(49, 75), s.Rational(33, 50)
lo, hi = s.Rational(47, 100), s.Rational(73, 100)
A = 1-q/2
f = 3*q-s.Rational(9, 2)*q**2+s.Rational(7, 4)*q**3
h = lambda v: 1-s.Rational(49, 25)*(v-s.Rational(4, 7))+8*(v-s.Rational(4, 7))**2
hp = lambda v: -s.Rational(49, 25)+16*(v-s.Rational(4, 7))


def bernstein(poly):
    p = s.Poly(s.expand(poly), t)
    n = p.degree()
    coefficients = [sum(p.nth(i)*s.binomial(j, i)/s.binomial(n, i)
                        for i in range(j+1)) for j in range(n+1)]
    assert all(v > 0 for v in coefficients)
    reconstruction = sum(v*s.binomial(n, j)*t**j*(1-t)**(n-j)
                         for j, v in enumerate(coefficients))
    assert s.expand(reconstruction-p.as_expr()) == 0
    return list(map(str, coefficients))


upper = hi-f-s.Rational(3, 2)*A*cb**2*q**2
intervals = [(0, s.Rational(1, 2)),
             (s.Rational(1, 2), s.Rational(5, 8)),
             (s.Rational(5, 8), s.Rational(3, 4)),
             (s.Rational(3, 4), 1)]
upper_cert = [{"interval": list(map(str, (a, b))),
               "coefficients": bernstein(upper.subs(q, a+(b-a)*t))}
              for a, b in intervals]
assert s.diff(f, q, 2).subs(q, hi) < 0
assert min(f.subs(q, lo), f.subs(q, hi)) > lo
assert (f/q).subs(q, lo) > 1

critical = json.loads((OUT.parent/"round3_theory"/"critical_global_certificate.json").read_text(encoding="utf-8"))
beta = s.Rational(critical["beta"])
hmin = s.Rational(17599, 20000)
assert s.expand(h(q)-hmin-8*(q-s.Rational(4, 7)-s.Rational(49, 400))**2) == 0
H = max(h(lo), h(hi))
Hp = max(abs(hp(lo)), abs(hp(hi)))
K = 3*(1-lo/2)**2
Lell = hi**2/4
E = s.Rational(3, 2)*(1-lo/2)*hi**2
X = cb**2

k, ell, e = 3*A**2, q**2*z/4, s.Rational(3, 2)*A*q**2*z
phi = x*(k+ell*x)**2*h(f+e*x)
derivative = (k+ell*x)*((k+3*ell*x)*h(f+e*x)+x*(k+ell*x)*e*hp(f+e*x))
assert s.expand(s.diff(phi, x)-derivative) == 0
L = (K+Lell*X)*((K+3*Lell*X)*H+X*(K+Lell*X)*E*Hp)
D = 2*cb*L
alpha, eta = beta/H**2, D/hmin
delta0 = min(cb-cs, alpha*H/(2*eta))
kappa = eta/(alpha*hmin)
assert delta0 > 0
assert 1-2*alpha*H > 0
assert eta*delta0 <= alpha*H/2
assert kappa > 0

values = {"c_star": cs, "c_bar": cb, "h_min": hmin, "H": H,
          "H_prime_absolute_bound": Hp, "k_bound": K,
          "ell_bound": Lell, "e_bound": E, "x_bound": X,
          "beta_from_critical_certificate": beta, "derivative_bound_L": L,
          "parameter_bound_D": D, "logistic_alpha": alpha,
          "logistic_eta": eta, "delta0": delta0, "kappa": kappa}
report = {
    "scope": "declared independent available-input/all-success-abort b=3 protocol",
    "conclusion": "0 < c-c_star <= delta0 implies limsup_n m_n^2 <= kappa*(c-c_star)",
    "critical_lemma": "V_next <= V - beta*m^4 at c=c_star; see round3_theory/critical_global_certificate.json and its independent audit",
    "uniform_capture_interval": [str(lo), str(hi)],
    "upper_capture_bernstein": upper_cert,
    "constants_exact": {key: str(value) for key, value in values.items()},
    "constants_decimal": {key: float(value) for key, value in values.items()},
    "checks": {
        "capture_bernstein_reconstruction": "passed",
        "derivative_identity": "passed",
        "logistic_comparison_monotonicity": "passed",
        "positive_delta0": "passed"},
    "limitation": "An upper bound proving continuous disappearance at onset, not an exact exponent or global fixed-point convergence theorem. Original-model uniqueness and novelty are separate questions."
}
(OUT/"continuous_onset_certificate.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
print(json.dumps({"exact_checks": "passed", "delta0": float(delta0),
                  "kappa": float(kappa), "upper_capture_coefficients": 16}, indent=2))
