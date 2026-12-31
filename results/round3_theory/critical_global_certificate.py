"""Exact global extinction certificate for b=3 and c <= 49/75.

This proves extinction for all physical moment initial states in the declared
available-input/all-success-abort protocol. It does not prove attraction above
the boundary or uniqueness of the original paper's microscopic interpretation.
"""
from itertools import product
from pathlib import Path
import json
import sympy as s

OUT = Path(__file__).resolve().parent
q,z,w,t,x = s.symbols("q z w t x", real=True)
cs = s.Rational(49,75)
lo,hi = s.Rational(47,100), s.Rational(73,100)
A = 1-q/2
f = 3*q-s.Rational(9,2)*q*q+s.Rational(7,4)*q**3


def cert(poly, variables):
    p=s.Poly(s.expand(poly), *variables)
    degrees=tuple(p.degree(v) for v in variables)
    coeffs=[]
    reconstructed=0
    for J in product(*(range(n+1) for n in degrees)):
        value=0
        for I in product(*(range(j+1) for j in J)):
            mon=s.prod(v**i for v,i in zip(variables,I))
            value+=p.coeff_monomial(mon)*s.prod(s.binomial(j,i)/s.binomial(n,i)
                                              for j,i,n in zip(J,I,degrees))
        assert value>0
        coeffs.append(str(value))
        basis=s.prod(s.binomial(n,j)*v**j*(1-v)**(n-j)
                     for v,n,j in zip(variables,degrees,J))
        reconstructed+=value*basis
    assert s.expand(reconstructed-p.as_expr())==0
    vals=[s.Rational(v) for v in coeffs]
    return {"variables":list(map(str,variables)), "degrees":degrees,
            "coefficient_order":"lexicographic multi-index; last index changes fastest",
            "coefficients":coeffs, "minimum":str(min(vals)), "count":len(vals)}


h=lambda u:1-s.Rational(49,25)*(u-s.Rational(4,7))+8*(u-s.Rational(4,7))**2
hp=lambda u:-s.Rational(49,25)+16*(u-s.Rational(4,7))
assert s.factor(h(q)-s.Rational(17599,20000)
                -8*(q-s.Rational(4,7)-s.Rational(49,400))**2)==0

upper=hi-f-s.Rational(3,2)*A*cs**2*q*q
intervals=[(0,s.Rational(1,2)),(s.Rational(1,2),s.Rational(5,8)),
           (s.Rational(5,8),s.Rational(3,4)),(s.Rational(3,4),1)]
upper_cert=[]
for aa,bb in intervals:
    upper_cert.append({"interval":[str(aa),str(bb)],
                       **cert(upper.subs(q,aa+(bb-aa)*t),(t,))})
assert s.diff(f,q,2).subs(q,hi)<0
assert min(f.subs(q,lo), f.subs(q,hi))>lo
assert (f/q).subs(q,lo)==s.Rational(50863,40000)>1

Q=f+s.Rational(3,2)*A*cs**2*q*q*z
D=s.expand(h(q)-cs**2*(3*A*A+cs**2*q*q*z/4)**2*h(Q))
D0=D.subs(z,0)
P=s.cancel(D0/(7*q-4)**2)
E=s.cancel((D-D0)/z)
assert s.expand(D-(7*q-4)**2*P-z*E)==0
P_cert=cert(P.subs(q,lo+(hi-lo)*t),(t,))
E_cert=cert(E.subs(q,lo+(hi-lo)*t),(t,z))

# Prove x(k+ell*x)^2 h(f+e*x) increases on 0 <= x <= cs^2.
k=3*A*A
ell=q*q*z/4
e=s.Rational(3,2)*A*q*q*z
phi=x*(k+ell*x)**2*h(f+e*x)
B=(k+3*ell*x)*h(f+e*x)+x*(k+ell*x)*e*hp(f+e*x)
assert s.expand(s.diff(phi,x)-(k+ell*x)*B)==0
B_cert=cert(s.expand(B.subs(x,cs**2*w)).subs(q,lo+(hi-lo)*t),(t,z,w))

report={
    "theorem":"b=3, 0<=c<=49/75, every physical initial state: m_n -> 0",
    "protocol":"independent available-input/all-success-abort modules",
    "q_eventual_strip":[str(lo),str(hi)],
    "q_low_growth_factor":str((f/q).subs(q,lo)),
    "q_strip_f_endpoints":[str(f.subs(q,lo)),str(f.subs(q,hi))],
    "h":"1 - (49/25)*(q-4/7) + 8*(q-4/7)^2",
    "h_global_minimum":"17599/20000",
    "upper_strip_certificates":upper_cert,
    "D0_divided_by_7q_minus_4_squared":P_cert,
    "D_minus_D0_divided_by_z":E_cert,
    "parameter_monotonicity_B":B_cert,
    "consequence":"V_n - V_(n+1) >= beta*m_n^4 after strip entry, beta=min Bernstein(E)>0",
    "beta":E_cert["minimum"],
    "limitations":"No global positive-branch convergence proved; novelty not established."
}
(OUT/"critical_global_certificate.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"exact_certificate":"passed","boundary":"49/75",
                  "positive_coefficient_counts":[P_cert["count"],E_cert["count"],B_cert["count"]],
                  "beta":E_cert["minimum"]},indent=2))
