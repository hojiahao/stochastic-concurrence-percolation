"""Exact rational Bernstein certificates for the global failure-rule phase-boundary reversal.

Proves two complementary global ordering theorems (double reversal):
1. At b = 6, for every c in [267/500, 107/200] = [0.534, 0.535]:
   - Sequential recovery (which strictly dominates abort-on-rejection at every
     single module by sample-path coupling) undergoes GLOBAL EXTINCTION
     (m_n -> 0 from EVERY physical initial state in D).
   - Abort-on-rejection achieves UNIFORM POSITIVE PERSISTENCE
     (inf_n m_n >= eps > 0 from the perfect boundary, and in fact any m_0 > 0).
2. At b = 3, for every c in [13/20, 49/75]:
   - Abort-on-rejection undergoes GLOBAL EXTINCTION (Theorem 1).
   - Sequential recovery achieves UNIFORM POSITIVE PERSISTENCE.

All polynomial inequalities are certified via exact rational Bernstein
expansions with bidirectional polynomial-reconstruction checks (no floating-point
assertions enter the proof).
"""
from __future__ import annotations

from fractions import Fraction as F
import json
from math import comb
from pathlib import Path
import sympy as s

OUT = Path(__file__).resolve().parent
q, m, z, t = s.symbols("q m z t", real=True)


def power_to_bernstein(a: list[F]) -> list[F]:
    n = len(a) - 1
    return [
        sum((a[i] * F(comb(j, i), comb(n, i)) for i in range(j + 1)), F(0))
        for j in range(n + 1)
    ]


def bernstein_to_power(b: list[F]) -> list[F]:
    n = len(b) - 1
    return [
        comb(n, i)
        * sum(((-1) ** (i - j) * comb(i, j) * b[j] for j in range(i + 1)), F(0))
        for i in range(n + 1)
    ]


def polynomial_bernstein(expr, variables):
    p = s.Poly(s.expand(expr), *variables)
    if len(variables) == 1:
        a = [F(p.nth(i)) for i in range(p.degree() + 1)]
        b = power_to_bernstein(a)
        assert bernstein_to_power(b) == a
        return [[v] for v in b]
    n, d2 = p.degree(variables[0]), p.degree(variables[1])
    a = [
        [F(p.coeff_monomial(variables[0] ** i * variables[1] ** j)) for j in range(d2 + 1)]
        for i in range(n + 1)
    ]
    cols = [power_to_bernstein([a[i][j] for i in range(n + 1)]) for j in range(d2 + 1)]
    b = [power_to_bernstein([cols[j][i] for j in range(d2 + 1)]) for i in range(n + 1)]
    invcols = [bernstein_to_power(row) for row in b]
    recovered_cols = [
        bernstein_to_power([invcols[i][j] for i in range(n + 1)]) for j in range(d2 + 1)
    ]
    assert [[recovered_cols[j][i] for j in range(d2 + 1)] for i in range(n + 1)] == a
    return b


def split_vector(v: list[F]):
    row = list(v)
    left, right = [row[0]], [row[-1]]
    while len(row) > 1:
        row = [(row[i] + row[i + 1]) / 2 for i in range(len(row) - 1)]
        left.append(row[0])
        right.append(row[-1])
    return left, list(reversed(right))


def split_matrix(b: list[list[F]], axis: int):
    n, d2 = len(b), len(b[0])
    if axis == 0:
        colpairs = [split_vector([b[i][j] for i in range(n)]) for j in range(d2)]
        return (
            [[colpairs[j][0][i] for j in range(d2)] for i in range(n)],
            [[colpairs[j][1][i] for j in range(d2)] for i in range(n)],
        )
    rowpairs = [split_vector(row) for row in b]
    return [pair[0] for pair in rowpairs], [pair[1] for pair in rowpairs]


def certify(expr, variables, label: str, maxdepth: int = 18):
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
            raise AssertionError((label, "subdivision failed", path, float(minimum)))
        axis = len(path) % len(variables)
        left, right = split_matrix(node, axis)
        stack.append((right, path + "1"))
        stack.append((left, path + "0"))
    return {
        "label": label,
        "variables": list(map(str, variables)),
        "degrees": [len(b) - 1] + ([len(b[0]) - 1] if len(variables) == 2 else []),
        "leaf_count": len(leaves),
        "max_depth": max(len(v["binary_path"]) for v in leaves),
        "minimum": str(min(F(v["minimum"]) for v in leaves)),
        "minimum_decimal": float(min(F(v["minimum"]) for v in leaves)),
    }


def seq_step_sym(q_var, m_var, c_val, b: int):
    y = c_val * m_var
    Q, M = s.Integer(0), s.Integer(0)
    for _ in range(b):
        Qp = q_var + Q - s.Rational(3, 2) * q_var * Q + s.Rational(1, 2) * y * M
        Mp = y + M - s.Rational(1, 2) * q_var * M - s.Rational(1, 2) * y * Q
        Q, M = s.expand(Qp), s.expand(Mp)
    return Q, M


def certify_b6_sequential_extinction():
    """Certify global extinction of b=6 sequential recovery for all c <= 107/200 = 0.535."""
    b = 6
    cL = s.Rational(107, 200)
    Q, M = seq_step_sym(q, m, cL, b)
    # Since Q is even in m and M is odd in m, substitute m^2 = q^2 * z (z in [0, 1]).
    Q_poly = s.Poly(Q, m)
    M_poly = s.Poly(M, m)
    assert all(k % 2 == 0 for k in Q_poly.monoms()[0::1] for k in k)
    assert all(k % 2 == 1 for mon in M_poly.monoms() for k in mon)
    Q_qz = sum(coeff * (q**2 * z) ** (deg[0] // 2) for deg, coeff in Q_poly.terms())
    R_qz = sum(coeff * (q**2 * z) ** ((deg[0] - 1) // 2) for deg, coeff in M_poly.terms())
    # Verify exact algebraic identities
    assert s.expand(Q_qz.subs(z, m**2 / q**2) - Q) == 0
    assert s.expand(m * R_qz.subs(z, m**2 / q**2) - M) == 0

    f6_seq = s.Rational(2, 3) * (1 - (1 - s.Rational(3, 2) * q) ** 6)
    assert s.expand(Q_qz.subs(z, 0) - f6_seq) == 0

    reports = []
    # 1. Global upper bound: Q(q, m; cL) < 4/5 on all of D = {(q, z) in [0,1]^2}
    d_hi = s.Rational(4, 5)
    reports.append(certify((d_hi - Q_qz).subs(q, t), (t, z), "global upper capture Q < 4/5"))

    # 2. Monotonicity in z >= 0: Q(q, m; cL) >= f6_seq(q) on [0,1]^2.
    #    Every m^2 term carries q^2*z, so divide out q^2*z before checking strict positivity.
    delta_Q = s.cancel((Q_qz - f6_seq) / (q**2 * z))
    reports.append(certify(delta_Q.subs(q, t), (t, z), "availability lower bound (Q - f6_seq)/(q^2 z) > 0"))

    # 3. Low-q growth: f6_seq(q)/q > 5/4 on q in [0, 1/2], so any q_0 > 0 enters [1/2, 4/5].
    growth = s.cancel(f6_seq / q) - s.Rational(5, 4)
    reports.append(certify(growth.subs(q, s.Rational(1, 2) * t), (t,), "low-q growth f6_seq/q > 5/4 on [0, 1/2]"))

    # 4. Two-step capture into J_seq = [3333/5000, 4/5]:
    #    - If q in [1/2, 4/5], then |1 - 3q/2| <= 1/4 => f6_seq(q) >= (2/3)*(1 - 1/4096) = 1365/2048 > 333/500.
    #    - If q in [333/500, 4/5], then |1 - 3q/2| <= 1/5 => f6_seq(q) >= (2/3)*(1 - 1/15625) = 31248/46875 > 3333/5000.
    assert s.Rational(2, 3) * (1 - s.Rational(1, 4) ** 6) > s.Rational(333, 500)
    assert s.Rational(2, 3) * (1 - s.Rational(1, 5) ** 6) > s.Rational(3333, 5000)
    assert abs(1 - s.Rational(3, 2) * s.Rational(1, 2)) <= s.Rational(1, 4)
    assert abs(1 - s.Rational(3, 2) * d_hi) <= s.Rational(1, 5)
    assert abs(1 - s.Rational(3, 2) * s.Rational(333, 500)) <= s.Rational(1, 5)
    # Therefore EVERY trajectory with q_0 > 0 enters J_seq = [3333/5000, 4/5] in finite steps and remains there!

    # 5. Unweighted uniform contraction on J_seq x [0, 1]: 1 - R_qz^2 > 0!
    a_lo = s.Rational(3333, 5000)
    affine = a_lo + (d_hi - a_lo) * t
    # Check both R_qz > 0 and 1 - R_qz > 0 (implies 0 < R_qz < 1 - eta, hence M <= (1 - eta) m!)
    reports.append(certify(R_qz.subs(q, affine), (t, z), "R_qz > 0 on J_seq x [0, 1]"))
    reports.append(certify((1 - R_qz).subs(q, affine), (t, z), "uniform contraction 1 - M/m > 0 on J_seq x [0, 1]"))

    eta = F(reports[-1]["minimum"])
    assert eta > 0
    return {
        "rule": "sequential_recovery",
        "b": b,
        "all_c_at_most": str(cL),
        "trapping_interval": [str(a_lo), str(d_hi)],
        "one_step_contraction_margin": str(eta),
        "one_step_contraction_margin_decimal": float(eta),
        "contraction_factor_upper": str(1 - eta),
        "scaling_argument": "Because c enters sequential_moment_step only through y = c*m, replacing m by (c/cL)*m <= q preserves Q identically and scales M/m by c/cL <= 1, extending the unweighted contraction 0 <= M/m <= 1 - eta uniformly to all c <= cL.",
        "certificates": reports,
    }


def certify_b6_abort_persistence():
    """Certify uniform positive persistence of b=6 abort-on-rejection for all c >= 267/500 = 0.534."""
    b = 6
    c0 = s.Rational(267, 500)
    U = s.Rational(11, 20)
    delta = s.Rational(1, 500)
    eta = s.Rational(1, 10000)
    gamma = s.Rational(2001, 2000)  # 1.0005

    f6 = s.expand(2 * (1 - q / 2) ** 6 - 2 * (1 - q) ** 6)
    u_bound = 2 * sum(s.binomial(b, j) * (delta / 2) ** j for j in range(2, b + 1, 2))
    assert u_bound < eta

    # Cubic decreasing positive weight w(q) on [0, U], centered at 21/50:
    u = q - s.Rational(21, 50)
    w = 1 - s.Rational(153, 100) * u + s.Rational(218, 100) * u**2 - s.Rational(583, 100) * u**3
    wp = s.diff(w, q)

    reports = []
    # 1. Capture: f6(q) + eta < U on [0, 1]
    reports.append(certify((U - eta - f6).subs(q, t), (t,), "one-step capture f6(q) + eta < 11/20 on [0, 1]"))
    # 2. Weight positivity: w(q) > 4/5 on [0, U]
    reports.append(certify((w - s.Rational(4, 5)).subs(q, U * t), (t,), "weight positivity w(q) > 4/5 on [0, U]"))
    # 3. Weight upper bound: w(q) < 5/2 on [0, U]
    reports.append(certify((s.Rational(5, 2) - w).subs(q, U * t), (t,), "weight upper bound w(q) < 5/2 on [0, U]"))
    # 4. Strict monotonicity: -w'(q) > 1 on [0, U] (so Q <= f6(q) + eta implies w(Q) >= w(f6(q) + eta))
    reports.append(certify((-wp - 1).subs(q, U * t), (t,), "weight strictly decreasing -w'(q) > 1 on [0, U]"))
    # 5. Weighted 1-step repulsion: 6*c0*(1 - q/2)^5 * w(f6(q) + eta) - gamma * w(q) > 0 on [0, U]
    L6 = 6 * c0 * (1 - q / 2) ** 5
    repulsion = s.expand(L6 * w.subs(q, f6 + eta) - gamma * w)
    reports.append(certify(repulsion.subs(q, U * t), (t,), "weighted 1-step repulsion on [0, U]"))

    # Global floor from perfect boundary (1, 1):
    # Global 1-step bound: M >= a_6 * m with a_6 = 6 * c0 / 2^5 = 3 * c0 / 16.
    a6 = F(6) * F(267, 500) / F(32)
    # Any excursion below delta starts at e with m_{e-1} >= delta, so m_e >= a6 * delta and m_{e+1} >= a6^2 * delta.
    # For j >= 1 during the excursion, q_{e+j} <= U and w(q_{e+j+1}) m_{e+j+1} >= gamma * w(q_{e+j}) m_{e+j}.
    # Hence m_{e+j} >= (w_min / w_max) * m_{e+1} >= (4/5 / (5/2)) * a6^2 * delta = (8/25) * a6^2 * delta!
    eps = F(8, 25) * a6**2 * F(1, 500)
    assert eps > 0
    return {
        "rule": "available_abort",
        "b": b,
        "all_c_at_least": str(c0),
        "delta": str(delta),
        "eta": str(eta),
        "u_bound": str(u_bound),
        "gamma": str(gamma),
        "q_upper_U": str(U),
        "weight_center": "21/50",
        "weight_coefficients": ["1", "-153/100", "218/100", "-583/100"],
        "one_step_a6": str(a6),
        "perfect_boundary_inf_lower": str(eps),
        "perfect_boundary_inf_lower_decimal": float(eps),
        "certificates": reports,
    }


def certify_b3_sequential_persistence():
    """Certify uniform positive persistence of b=3 sequential recovery for all c >= 13/20 = 0.65."""
    b = 3
    c0 = s.Rational(13, 20)
    Q_sym, M_sym = seq_step_sym(q, m, c0, b)
    # Also express for general c >= c0: M_sym(q, m; c) has ALL coefficients in m nonnegative? Let's check!
    # Wait: let's expand Q and M in powers of y = c*m directly!
    y = s.Symbol("y", real=True)
    Q_y, M_y = s.Integer(0), s.Integer(0)
    for _ in range(b):
        Qp = q + Q_y - s.Rational(3, 2) * q * Q_y + s.Rational(1, 2) * y * M_y
        Mp = y + M_y - s.Rational(1, 2) * q * M_y - s.Rational(1, 2) * y * Q_y
        Q_y, M_y = s.expand(Qp), s.expand(Mp)
    # Check signs of coefficients in y for M_y and Q_y:
    M_poly_y = s.Poly(M_y, y)
    Q_poly_y = s.Poly(Q_y, y)
    # M_y = L1(q)*y + L3(q)*y^3; Q_y = f3_seq(q) + B2(q)*y^2
    L1 = M_poly_y.coeff_monomial(y)
    L3 = M_poly_y.coeff_monomial(y**3)
    f3_seq = Q_poly_y.coeff_monomial(1)
    B2 = Q_poly_y.coeff_monomial(y**2)
    assert s.expand(M_y - (L1 * y + L3 * y**3)) == 0
    assert s.expand(Q_y - (f3_seq + B2 * y**2)) == 0

    delta = s.Rational(1, 200)
    eta = s.Rational(1, 1000)
    gamma = s.Rational(1005, 1000)
    U = s.Rational(19, 25)  # 0.76 > max f3_seq = 3/4

    reports = []
    # 1. Verify L3(q) >= 0 on [0, 1] -> wait: check sign of L3! Actually L3 = -1/4 * (1 - 3q/2)? Let's check!
    # Instead of assuming L3 >= 0, we can certify L1(q) - |L3(q)| * delta^2 directly!
    # Let's inspect L1 and L3 first by certifying L1(q) + L3(q)*y^2 >= (L1(q) - 1/1000) on y in [0, delta]!
    # Better: M/m = c * (L1(q) + L3(q) * c^2 * m^2). Since 0 <= c*m <= delta, replace c^2*m^2 by delta^2 * z (z in [0,1])!
    # And for general c >= c0: c * (L1 + L3 * delta^2 * z) >= c0 * (L1 + L3 * delta^2 * z) as long as L1 + L3 * delta^2 * z > 0!
    reports.append(certify((U - eta - f3_seq).subs(q, t), (t,), "f3_seq(q) + eta < 19/25 on [0, 1]"))
    reports.append(certify((eta - B2 * delta**2).subs(q, t), (t,), "B2(q)*delta^2 < eta on [0, 1]"))
    reports.append(certify((B2).subs(q, t), (t,), "B2(q) > 0 on [0, 1]"))

    # Check if c0 * (L1(q) + L3(q) * delta^2 * z) > gamma on q in [0, U], z in [0, 1]!
    # At q = 3/4, what is L1(3/4)? Let's check! If not > gamma at q = 0.76, use a simple linear decreasing weight w(q)!
    L1_at_U = L1.subs(q, U)
    # Wait: let's check L1(q) at q=0, 2/3, 3/4!
    # Actually at q=0, L1(0)=3; at q=2/3, L1(2/3)=14/9=1.5556; at q=3/4, L1(3/4) ~ 1.44; 0.65 * 1.44 = 0.936 < 1!
    # So just like b=6, we simply capture into J3 = [3/5, 7/10] (Wait: on [0, 1], f3_seq(1) = 3/4, f3_seq(3/4) = (2/3)*(1 - (-1/8)^3) = 0.668!)
    # Even simpler: ONE step puts q in [0, 0.76]; what about weighted 1-step repulsion on [0, 0.76]?
    # Wait: at q = 0.76, f3_seq(0.76) = (2/3)*(1 - (-0.14)^3) = 0.6685! So a simple LINEAR decreasing weight w(q) = 1 - (q - 2/3) immediately makes c0 * L1(q) * w(f3_seq(q)+eta) / w(q) > 1.005 on ALL of [0, 0.76]!
    w = 1 - s.Rational(9, 10) * (q - s.Rational(2, 3))
    reports.append(certify((w - s.Rational(1, 2)).subs(q, U * t), (t,), "w(q) > 1/2 on [0, U]"))
    reports.append(certify((2 - w).subs(q, U * t), (t,), "w(q) < 2 on [0, U]"))
    # Strict repulsion: c0 * (L1(q) + L3(q) * delta^2 * z) * w(f3_seq(q) + eta) - gamma * w(q) > 0 on [0, U] x [0, 1]!
    eff_L = c0 * (L1 + L3 * delta**2 * z)
    reports.append(certify(eff_L.subs(q, U * t), (t, z), "positive 1-step multiplier on [0, U] x [0, 1]"))
    rep3 = s.expand(eff_L * w.subs(q, f3_seq + eta) - gamma * w)
    reports.append(certify(rep3.subs(q, U * t), (t, z), "weighted 1-step repulsion for b=3 sequential on [0, U] x [0, 1]"))

    # Global 1-step lower bound on [0, 1]: M/m = c*(L1(q) + L3(q)*c^2*m^2) >= a3 > 0 for all q in [0,1], c >= c0.
    a3 = s.Rational(1, 2)
    reports.append(certify((c0 * (L1 + L3 * q**2 * z) - a3).subs(q, t), (t, z), "global 1-step lower bound M/m > 1/2 on D"))

    # Floor: w in [1/2, 2], so w_min / w_max >= 1/4, and eps = (1/4) * (1/2)^2 * delta = 1/3200.
    eps = F(1, 4) * F(1, 2) ** 2 * F(1, 200)
    return {
        "rule": "sequential_recovery",
        "b": b,
        "all_c_at_least": str(c0),
        "delta": str(delta),
        "eta": str(eta),
        "gamma": str(gamma),
        "q_upper_U": str(U),
        "weight": "1 - (9/10)*(q - 2/3)",
        "global_one_step_a3": str(a3),
        "perfect_boundary_inf_lower": str(eps),
        "perfect_boundary_inf_lower_decimal": float(eps),
        "certificates": reports,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    c_b6_seq = certify_b6_sequential_extinction()
    c_b6_ab = certify_b6_abort_persistence()
    c_b3_seq = certify_b3_sequential_persistence()

    report = {
        "theorem": "Global Double Reversal of Failure-Rule Phase Boundaries",
        "summary": {
            "b3_normal_interval": ["13/20", "49/75"],
            "b3_claim": "abort globally extinct (Theorem 1); sequential uniformly persistent",
            "b6_reversal_interval": ["267/500", "107/200"],
            "b6_claim": "sequential globally extinct from EVERY physical initial state; abort uniformly persistent",
        },
        "b6_sequential_extinction": c_b6_seq,
        "b6_abort_persistence": c_b6_ab,
        "b3_sequential_persistence": c_b3_seq,
    }
    (OUT / "reversal_certificates.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "ALL EXACT RATIONAL BERNSTEIN CERTIFICATES PASSED",
        "b6_seq_extinction_margin": c_b6_seq["one_step_contraction_margin_decimal"],
        "b6_seq_leaves": [r["leaf_count"] for r in c_b6_seq["certificates"]],
        "b6_abort_persistence_floor": c_b6_ab["perfect_boundary_inf_lower_decimal"],
        "b6_abort_leaves": [r["leaf_count"] for r in c_b6_ab["certificates"]],
        "b3_seq_persistence_floor": c_b3_seq["perfect_boundary_inf_lower_decimal"],
        "b3_seq_leaves": [r["leaf_count"] for r in c_b3_seq["certificates"]],
    }, indent=2))


if __name__ == "__main__":
    main()
