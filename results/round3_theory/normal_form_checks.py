"""High-precision center manifolds and positive-branch continuation.

Only local bifurcation statements are tested here. No basin/global threshold
claim follows from solving fixed points of F or F^2.
"""
from pathlib import Path
from math import comb
import csv
import json

import mpmath as mp
import sympy as sp

mp.mp.dps = 80
folder = Path(__file__).parent


def kernel(q, m, c, b):
    a, d = 1-q/2, c*m/2
    even = mp.fsum(comb(b, j)*a**(b-j)*d**j for j in range(0, b+1, 2))
    odd = mp.fsum(comb(b, j)*a**(b-j)*d**j for j in range(1, b+1, 2))
    return 2*even-2*(1-q)**b, 2*odd


def zero_map(q, b):
    return kernel(q, mp.mpf(0), mp.mpf(0), b)[0]


def return_map(q, m, c, b, period):
    for _ in range(period):
        q, m = kernel(q, m, c, b)
    return q, m


def zero_orbit(b):
    q = mp.mpf(1)
    for _ in range(5000):
        q = zero_map(q, b)
    period = 1 if b <= 5 else 2
    if period == 1:
        q = mp.findroot(lambda x: zero_map(x, b)-x, q, tol=mp.mpf("1e-72"))
        return [q]
    qa, qb = mp.findroot(lambda a, d: (zero_map(a, b)-d, zero_map(d, b)-a),
                        (q, zero_map(q, b)), tol=mp.mpf("1e-72"))
    # Fix the phase convention so cubic coefficients can be compared.
    return [min(qa, qb), max(qa, qb)]


normal_rows, continuation = [], []
max_taylor_error = mp.mpf(0)
for b in range(2, 11):
    orbit = zero_orbit(b)
    p = len(orbit)
    c0 = 1/(b*mp.fprod(1-q/2 for q in orbit)**(mp.mpf(b-1)/p))
    coeff = []
    for q in orbit:
        a = 1-q/2
        d = -b*a**(b-1)+2*b*(1-q)**(b-1)
        qa = mp.mpf(b*(b-1))/4*c0**2*a**(b-2)
        linear = b*c0*a**(b-1)
        cross = -mp.mpf(b*(b-1))/2*c0*a**(b-2)
        cubic = mp.mpf(b*(b-1)*(b-2))/24*c0**3*a**(b-3)
        coeff.append((d, qa, linear, cross, cubic))
    affine_a, affine_b = mp.mpf(1), mp.mpf(0)
    for d, qa, linear, cross, cubic in coeff:
        affine_a = d/linear**2*affine_a
        affine_b = d/linear**2*affine_b+qa/linear**2
    h0 = affine_b/(1-affine_a)
    h, accumulated_l, K = h0, mp.mpf(1), mp.mpf(0)
    for d, qa, linear, cross, cubic in coeff:
        K += (cross*h+cubic)/linear*accumulated_l**2
        h = (d*h+qa)/linear**2
        accumulated_l *= linear
    assert abs(h-h0) < mp.mpf("1e-65")
    assert abs(accumulated_l-1) < mp.mpf("1e-65")
    assert K < 0
    eps = mp.mpf("1e-12")
    _, mout = return_map(orbit[0]+h0*eps**2, eps, c0, b, p)
    measured_K = (mout-eps)/eps**3
    rel = abs(measured_K/K-1)
    max_taylor_error = max(max_taylor_error, rel)
    assert rel < mp.mpf("1e-20")
    slope = -p/(c0*K)
    normal_rows.append({
        "b": b, "period": p, "phase": "lower q if period2",
        "q_phase0": mp.nstr(orbit[0], 35),
        "q_phase1": mp.nstr(orbit[1], 35) if p == 2 else "",
        "c_local": mp.nstr(c0, 35), "center_h0": mp.nstr(h0, 35),
        "return_map_cubic_K": mp.nstr(K, 35),
        "dm_squared_dc_prediction": mp.nstr(slope, 35),
        "direct_Taylor_relative_error": mp.nstr(rel, 8),
        "scope": "local supercritical bifurcation; not a global threshold proof",
    })
    if b in (3, 5, 6, 10):
        for dc_text in ("0.001", "0.00001", "0.0000001"):
            dc = mp.mpf(dc_text)
            c = c0+dc
            pred_m = mp.sqrt(slope*dc)
            pred_q = orbit[0]+h0*pred_m**2
            def residual(q, m):
                qq, mm = return_map(q, m, c, b, p)
                return qq-q, mm-m
            qsol, msol = mp.findroot(residual, (pred_q, pred_m),
                                    tol=mp.mpf("1e-65"), maxsteps=100)
            assert 0 < msol <= qsol <= 1
            second = kernel(qsol, msol, c, b)
            J = mp.matrix([[mp.diff(lambda x: return_map(x, msol, c, b, p)[i], qsol),
                            mp.diff(lambda x: return_map(qsol, x, c, b, p)[i], msol)]
                           for i in range(2)])
            eig = mp.eig(J, left=False, right=False)
            spectral_radius = max(abs(x) for x in eig)
            assert spectral_radius < 1
            continuation.append({
                "b": b, "period": p, "delta_c": dc_text,
                "c": mp.nstr(c, 35), "q_phase0": mp.nstr(qsol, 35),
                "m_phase0": mp.nstr(msol, 35),
                "q_phase1": mp.nstr(second[0], 35) if p == 2 else "",
                "m_phase1": mp.nstr(second[1], 35) if p == 2 else "",
                "observed_m_squared_over_dc": mp.nstr(msol**2/dc, 25),
                "predicted_m_squared_over_dc": mp.nstr(slope, 25),
                "relative_slope_error": mp.nstr(abs(msol**2/dc/slope-1), 12),
                "return_map_spectral_radius": mp.nstr(spectral_radius, 25),
                "residual_norm": mp.nstr(max(abs(x) for x in residual(qsol, msol)), 8),
            })

for name, rows in (("local_normal_forms.csv", normal_rows),
                   ("positive_branch_continuation.csv", continuation)):
    with (folder/name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

# Exact symbolic checks for b=3, including positivity certificates.
A, t, q, m, c = sp.symbols("A t q m c", real=True)
# Use rationals: mpmath coefficients must not enter exact checks.
ap, am = 1-q/2+c*m/2, 1-q/2-c*m/2
Q, M = sp.expand(ap**3+am**3-2*(1-q)**3), sp.expand(ap**3-am**3)
D = 16*A**2-12*A+5
cA = 3/D
mA2 = 4*(A-1)*(7*A-5)*D**2/27
subs = {q: 2*(1-A), c: cA, m**2: mA2, m**4: mA2**2}
assert sp.factor(sp.expand(Q-q).subs(subs)) == 0
assert sp.factor(sp.cancel((M-m)/m).subs(subs)) == 0
J = sp.Matrix([Q, M]).jacobian([q, m])
trace = sp.factor(sp.expand(sp.trace(J)).subs(subs))
det = sp.factor(sp.expand(J.det()).subs(subs))
expected_jury1 = 8*A*(A-1)*(7*A-5)*(8*A-3)/D
P = 112*A**4-207*A**3+141*A**2-42*A+5
R = -336*A**4+648*A**3-418*A**2+102*A-5
assert sp.factor(1-trace+det-expected_jury1) == 0
assert sp.factor(1+trace+det-8*P/D) == 0
assert sp.factor(1-det-2*R/D) == 0
certificates = {}
for name, poly in (("P", P), ("R", R)):
    transformed = sp.Poly(sp.expand(poly.subs(A, sp.Rational(1, 2)
                                            + sp.Rational(3, 14)*t)), t)
    bernstein = [sp.simplify(sum(transformed.nth(j)*sp.binomial(k, j)
                                /sp.binomial(4, j) for j in range(k+1)))
                 for k in range(5)]
    assert all(x > 0 for x in bernstein)
    certificates[name] = [str(x) for x in bernstein]
audit = {
    "mpmath_digits": mp.mp.dps,
    "normal_forms_checked": len(normal_rows),
    "continuation_points_checked": len(continuation),
    "maximum_direct_Taylor_relative_error": mp.nstr(max_taylor_error, 12),
    "b3_Bernstein_positive_certificates": certificates,
    "scope": "Local bifurcation and physical fixed-point classification; global convergence not proved.",
}
(folder/"audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
print(json.dumps(audit, indent=2))
