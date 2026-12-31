"""Exact local scaling and small-availability capture checks for b=3.

The equilibrium expansion does not assert global convergence of positive
trajectories, nor a universality class. Persistence is trajectory-wise;
there is no lower bound uniform over arbitrarily small positive initial m.
"""
from pathlib import Path
import json
import sympy as sp
import mpmath as mp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "quantum_upgrade_critical"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    q, u, c, m, lam = sp.symbols("q u c m lam", real=True)
    s = 1 - q / 2
    f = 2 * s**3 - 2 * (1 - q)**3
    Q = f + sp.Rational(3, 2) * s * c**2 * m**2
    M = 3 * c * s**2 * m + c**3 * m**3 / 4
    F = sp.expand(Q.subs(m**2, u) - q)
    G = 3 * c * s**2 + c**3 * u / 4 - 1
    star = {q: sp.Rational(4, 7), u: 0, c: sp.Rational(49, 75)}
    J = sp.Matrix([[sp.diff(F, q), sp.diff(F, u)],
                   [sp.diff(G, q), sp.diff(G, u)]]).subs(star)
    derivative = -J.inv() * sp.Matrix([sp.diff(F, c), sp.diff(G, c)]).subs(star)
    assert derivative[0] == sp.Rational(16875, 13034)
    assert derivative[1] == sp.Rational(63281250, 15647317)
    assert J.det() != 0

    # Capture from any q>0, before q first reaches 1/4.
    ratio_gap = sp.factor(f / q - sp.Rational(127, 64))
    assert sp.expand(ratio_gap - (4*q-1)*(28*q-65)/64) == 0
    invariance_gap = sp.factor(f - sp.Rational(1, 4))
    assert sp.expand(invariance_gap - (1-q)*(-7*q*q+11*q-1)/4) == 0
    # -7q^2+11q-1 is concave and positive at both endpoints [1/4,1].
    assert min((-7*q*q+11*q-1).subs(q, x)
               for x in (sp.Rational(1,4), sp.Integer(1))) > 0

    jac = sp.Matrix([Q, M]).jacobian([q, m])
    characteristic_object = jac.charpoly(lam)
    characteristic = sp.Poly(sp.expand(characteristic_object.as_expr().subs(characteristic_object.gen, lam)), m)
    assert all(power[0] % 2 == 0 for power, _ in characteristic.terms())
    polynomial = sum(coef * u**(power[0] // 2)
                     for power, coef in characteristic.terms())
    eigen_slopes = {}
    for eigen in (sp.Integer(1), -sp.Rational(3,7)):
        at = {**star, lam: eigen}
        total_c = sp.diff(polynomial, c) + sp.diff(polynomial, q)*derivative[0] + sp.diff(polynomial, u)*derivative[1]
        slope = sp.simplify(-total_c.subs(at) / sp.diff(polynomial, lam).subs(at))
        eigen_slopes[str(eigen)] = str(slope)
    assert eigen_slopes["1"] == "-150/49"

    mp.mp.dps = 80
    cs = mp.mpf(49) / 75
    qs = mp.mpf(4) / 7
    qc = mp.mpf(str(derivative[0].p)) / int(derivative[0].q)
    amplitude = mp.mpf(str(derivative[1].p)) / int(derivative[1].q)
    rows = []
    for k in (3,4,5,6,7,8):
        delta = mp.mpf(10)**(-k)
        cv = cs + delta
        def residual(qv, uv):
            sv = 1-qv/2
            return (2*sv**3-2*(1-qv)**3+mp.mpf('1.5')*sv*cv**2*uv-qv,
                    3*cv*sv**2+cv**3*uv/4-1)
        qv, uv = mp.findroot(residual, (qs+qc*delta, amplitude*delta))
        mv = mp.sqrt(uv)
        entries = [[mp.mpf(str(x)) for x in row] for row in
                   sp.lambdify((q,m,c), jac, "mpmath")(qv,mv,cv).tolist()]
        eigenvalues = mp.eig(mp.matrix(entries), left=False, right=False)
        assert all(abs(x)<1 for x in eigenvalues)
        rows.append({"delta":mp.nstr(delta,12), "q":mp.nstr(qv,40),
                     "m_squared":mp.nstr(uv,40), "m_squared_over_delta":mp.nstr(uv/delta,40),
                     "eigenvalues":[mp.nstr(x,30) for x in eigenvalues]})
    report = {
        "critical_c":"49/75", "critical_q":"4/7",
        "small_q_growth_factor":"127/64", "small_q_domain":"0<q<=1/4",
        "growth_gap_factorization":str(ratio_gap), "invariant_quarter_gap":str(invariance_gap),
        "implicit_jacobian_determinant":str(J.det()),
        "dq_dc":str(derivative[0]), "d_m_squared_dc":str(derivative[1]),
        "amplitude_decimal":mp.nstr(amplitude,40), "eigenvalue_c_derivatives":eigen_slopes,
        "local_branch_samples":rows,
        "proof_scope":"Exact symbolic identities and local implicit-function derivatives; numerical samples only illustrate the local attracting equilibrium branch. The all-positive-initial-state persistence extension also uses the existing low-quality-excursion proof; no uniform lower bound over all initial m>0 or global fixed-point convergence is asserted.",
    }
    (OUT/"critical_scaling.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("d_m_squared_dc","eigenvalue_c_derivatives","proof_scope")},indent=2))


if __name__ == "__main__":
    main()
