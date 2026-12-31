"""Exact Bernstein extinction certificates for b=5 and b=6.

The LP used to discover weights is not part of the proof. Every asserted
inequality below is checked with rational polynomial coefficients.
"""
from fractions import Fraction as F
from math import comb
from pathlib import Path
import json
import sympy as s

OUT = Path(__file__).resolve().parent
q, z, t = s.symbols("q z t", real=True)


def power_to_bernstein(a):
    n = len(a)-1
    return [sum((a[i]*F(comb(j, i), comb(n, i)) for i in range(j+1)), F(0))
            for j in range(n+1)]


def bernstein_to_power(b):
    n = len(b)-1
    return [comb(n, i)*sum(((-1)**(i-j)*comb(i, j)*b[j]
                           for j in range(i+1)), F(0)) for i in range(n+1)]


def polynomial_bernstein(expr, variables):
    p = s.Poly(s.expand(expr), *variables)
    if len(variables) == 1:
        a = [F(p.nth(i)) for i in range(p.degree()+1)]
        b = power_to_bernstein(a)
        assert bernstein_to_power(b) == a
        return [[v] for v in b]
    n, m = p.degree(variables[0]), p.degree(variables[1])
    a = [[F(p.coeff_monomial(variables[0]**i*variables[1]**j))
          for j in range(m+1)] for i in range(n+1)]
    cols = [power_to_bernstein([a[i][j] for i in range(n+1)])
            for j in range(m+1)]
    b = [power_to_bernstein([cols[j][i] for j in range(m+1)])
         for i in range(n+1)]
    invcols = [bernstein_to_power(row) for row in b]
    recovered_cols = [bernstein_to_power([invcols[i][j] for i in range(n+1)])
                      for j in range(m+1)]
    assert [[recovered_cols[j][i] for j in range(m+1)]
            for i in range(n+1)] == a
    return b


def split_vector(v):
    row = list(v)
    left, right = [row[0]], [row[-1]]
    while len(row) > 1:
        row = [(row[i]+row[i+1])/2 for i in range(len(row)-1)]
        left.append(row[0]); right.append(row[-1])
    return left, list(reversed(right))


def split_matrix(b, axis):
    n, m = len(b), len(b[0])
    if axis == 0:
        colpairs = [split_vector([b[i][j] for i in range(n)]) for j in range(m)]
        return ([[colpairs[j][0][i] for j in range(m)] for i in range(n)],
                [[colpairs[j][1][i] for j in range(m)] for i in range(n)])
    rowpairs = [split_vector(row) for row in b]
    return [pair[0] for pair in rowpairs], [pair[1] for pair in rowpairs]


def certify(expr, variables, label, maxdepth=16):
    b = polynomial_bernstein(expr, variables)
    stack = [(b, "")]
    leaves = []
    while stack:
        node, path = stack.pop()
        minimum = min(map(min, node))
        if minimum > 0:
            leaves.append({"binary_path": path, "minimum": str(minimum)})
            continue
        if len(path) >= maxdepth:
            raise AssertionError((label, "subdivision not certified", path, float(minimum)))
        axis = len(path) % len(variables)
        left, right = split_matrix(node, axis)
        stack.append((right, path+"1")); stack.append((left, path+"0"))
    return {"label": label, "variables": list(map(str, variables)),
            "degrees": [len(b)-1] + ([len(b[0])-1] if len(variables)==2 else []),
            "root_bernstein_coefficients": [[str(v) for v in row] for row in b],
            "subdivision_rule": "split q-normalized t at even path depth, z at odd depth; univariate always t; midpoint de Casteljau",
            "leaves": leaves, "leaf_count": len(leaves),
            "max_depth": max(len(v["binary_path"]) for v in leaves),
            "minimum": str(min(F(v["minimum"]) for v in leaves))}


def run_case(b, cl, lo, hi, center, coeffs):
    A = 1-q/2
    y = cl**2*q**2*z
    Q = 2*sum(s.binomial(b, j)*A**(b-j)*y**(j//2)/2**j
              for j in range(0, b+1, 2))-2*(1-q)**b
    R = 2*sum(s.binomial(b, j)*A**(b-j)*y**((j-1)//2)/2**j
              for j in range(1, b+1, 2))
    f = 2*(A**b-(1-q)**b)
    h = lambda v: sum(a*(v-center)**j for j, a in enumerate(coeffs))
    affine = lo+(hi-lo)*t
    reports = []
    reports.append(certify((hi-Q.subs(z, 1)).subs(q, t), (t,), "global upper capture"))
    # f'=b*A^(b-1)*(2*((1-q)/A)^(b-1)-1). The ratio strictly
    # decreases with q, so f has one maximum and its interval minimum
    # is at an endpoint. Concavity on the whole strip is not assumed.
    assert s.diff((1-q)/A, q).subs(q, lo) < 0
    assert min(f.subs(q, lo), f.subs(q, hi)) > lo
    growth = s.cancel(f/q)-s.Rational(11, 10)
    reports.append(certify(growth.subs(q, lo*t), (t,), "low-q growth > 11/10"))
    reports.append(certify((h(q)-s.Rational(1, 10)).subs(q, affine), (t,), "weight h > 1/10"))
    defect = s.Poly(s.expand(h(q)-cl**2*R**2*h(Q)), q, z).as_expr()
    reports.append(certify(defect.subs(q, affine), (t, z), "Lyapunov defect"))
    eta = F(reports[-1]["minimum"])
    H = max(F(v[0]) for v in reports[-2]["root_bernstein_coefficients"])+F(1, 10)
    # A coarse coefficient upper bound is enough, even before subdivision.
    assert eta > 0 and H > 0
    rho = 1-eta/H
    assert 0 < rho < 1
    return {"b": b, "all_c_at_most": str(cl), "capture_interval": [str(lo), str(hi)],
            "weight_center": str(center), "weight_coefficients": list(map(str, coeffs)),
            "uniform_parameter_argument": "At c<=cl replace m by (c/cl)m. Q is unchanged; (M/m)^2 is multiplied by (c/cl)^2, hence endpoint Lyapunov defect is a lower bound because h(Q)>0.",
            "certificate_groups": reports, "eta": str(eta), "H": str(H), "rho": str(rho),
            "eta_decimal": float(eta), "rho_decimal": float(rho),
            "conclusion": "all physical initial states m_n -> 0, uniformly exponentially after finite capture"}


if __name__ == "__main__":
    cases = [(5, s.Rational(111, 200), s.Rational(13, 50), s.Rational(13, 20),
              s.Rational(23, 50), [1, -s.Rational(263, 100), s.Rational(953, 100), -s.Rational(576, 25)]),
             (6, s.Rational(13, 25), s.Rational(1, 5), s.Rational(5, 8),
              s.Rational(33, 80), [1, -s.Rational(69, 20), s.Rational(297, 20), -s.Rational(197, 10)])]
    for args in cases:
        result = run_case(*args)
        (OUT/f"extinction_b{args[0]}_certificate.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
        print(json.dumps({"b": result["b"], "all_c_at_most": result["all_c_at_most"],
                          "eta": result["eta_decimal"], "rho": result["rho_decimal"],
                          "leaf_counts": [g["leaf_count"] for g in result["certificate_groups"]]}, indent=2), flush=True)
