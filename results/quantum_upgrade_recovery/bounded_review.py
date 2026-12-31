"""Bounded independent review of the two recovery phase certificates.

Uses an independent three-label transition matrix, direct power-to-Bernstein
conversion, a separate rational interval implementation, SymPy-derived
Jacobians, and a DIFFERENT outward grid (10**150) for the 4096-step entry.
Does not import either certificate script or the project's Bernstein helper.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
import json
from math import comb
from pathlib import Path
import time

import sympy as s

HERE = Path(__file__).resolve().parent


def bernstein(poly, variables):
    p = s.Poly(s.expand(poly), *variables)
    degrees = p.degree_list()
    terms = p.terms()
    output = {}
    for index in product(*(range(n + 1) for n in degrees)):
        coefficient = s.Integer(0)
        for power, a in terms:
            if all(k <= i for k, i in zip(power, index)):
                ratio = s.prod(s.Rational(comb(i, k), comb(n, k))
                               for i, k, n in zip(index, power, degrees))
                coefficient += a * ratio
        output[index] = coefficient
    return output


def recovery_review():
    q, y, w, z, t = s.symbols("q y w z t", real=True)
    labels = (-1, 0, 1)
    incoming = ((q-y)/2, 1-q, (q+y)/2)
    transition = s.zeros(3)
    for col, old in enumerate(labels):
        for new, probability in zip(labels, incoming):
            signed = (int(old + new > 0) - int(old + new < 0))
            transition[labels.index(signed), col] += probability
    distribution = transition**6 * s.Matrix([0, 1, 0])
    Qy = s.expand(distribution[0] + distribution[2])
    Ry = s.cancel((distribution[2] - distribution[0]) / y)
    def even_to_w(poly):
        p = s.Poly(s.expand(poly), y)
        assert all(k[0] % 2 == 0 for k, _ in p.terms())
        return s.expand(sum(a*w**(k[0]//2) for k, a in p.terms()))
    Qw, Rw = map(even_to_w, (Qy, Ry))
    original = json.loads((HERE / "recovery_extinction_certificate.json").read_text())
    assert s.expand(Qw - s.sympify(original["Q_polynomial_q_w"], locals={"q":q,"w":w})) == 0
    assert s.expand(Rw - s.sympify(original["R_polynomial_q_w"], locals={"q":q,"w":w})) == 0
    c0, lo, hi, eps = map(s.Rational, ("267/500", "333/500", "4/5", "1/2000"))
    f = s.Rational(2,3) * (1-(1-3*q/2)**6)
    assert s.expand(Qw.subs(w,0)-f) == 0
    Q, R = [s.expand(p.subs(w,c0**2*q**2*z)) for p in (Qw,Rw)]
    correction = s.cancel((Qw-f)/w).subs(w,c0**2*q**2*z)
    specs = [
        ("positive quality correction", correction, (0,1), s.Rational(2,5), (t,z)),
        ("global upper capture first half", hi-Q, (0,s.Rational(1,2)), s.Rational(1,100), (t,z)),
        ("global upper capture second half", hi-Q, (s.Rational(1,2),1), s.Rational(1,100), (t,z)),
        ("positive R in captured strip", R, (lo,hi), s.Rational(7,5), (t,z)),
        ("uniform contraction in captured strip", 1-eps-c0*R, (lo,hi), s.Rational(1,1000), (t,z)),
        ("finite lower capture growth", s.cancel(f/q)-1-eps, (0,lo), s.Rational(1,2000), (t,)),
    ]
    checked = []
    for label, polynomial, (a,b), claimed, variables in specs:
        coefficients = bernstein(polynomial.subs(q,a+(b-a)*t), variables)
        minimum = min(coefficients.values())
        assert minimum > claimed
        checked.append({"label":label,"degree":s.Poly(polynomial,q,z).degree_list(),
                        "minimum":str(minimum),"claimed_lower_bound":str(claimed)})
    assert s.expand(s.diff(f,q) - 6*(1-3*q/2)**5) == 0
    endpoints = [s.factor(f.subs(q,v)-lo) for v in (lo,hi)]
    assert min(endpoints)>0
    return {"independent_kernel":"three-label transition matrix, sixth power",
            "polynomials_match":True,"exact_Bernstein_checks":checked,
            "capture_endpoint_margins":list(map(str,endpoints)),
            "all_initial_state_argument":"Global Q<4/5, positive correction Q>=f, geometric lower capture below333/500, endpoint minimum of unimodal f on strip, then uniform mean contraction1999/2000. Physical q=0 is empty; c=0 becomes zero mean directly.",
            "parameter_extension":"For c<=267/500, z=(cm/(c0*q))^2 is physical, Q unchanged and cR<=c0R because R>0."}


@dataclass(frozen=True)
class Interval:
    lo: F
    hi: F
    def __post_init__(self):
        object.__setattr__(self,"lo",F(self.lo))
        object.__setattr__(self,"hi",F(self.hi))
        assert self.lo<=self.hi
    def __add__(self,other):
        x=iv(other); return Interval(self.lo+x.lo,self.hi+x.hi)
    __radd__=__add__
    def __neg__(self): return Interval(-self.hi,-self.lo)
    def __sub__(self,other): return self+-iv(other)
    def __rsub__(self,other): return iv(other)+-self
    def __mul__(self,other):
        x=iv(other); ends=[a*b for a in (self.lo,self.hi) for b in (x.lo,x.hi)]
        return Interval(min(ends),max(ends))
    __rmul__=__mul__
    def __truediv__(self,other): return self*(1/F(other))
    def __pow__(self,n):
        assert int(n)==n and n>=0
        if n==0:return iv(1)
        ends=[self.lo**n,self.hi**n]
        return Interval(F(0) if n%2==0 and self.lo<=0<=self.hi else min(ends),max(ends))
    def norm(self): return max(abs(self.lo),abs(self.hi))
    def serialize(self):return [str(self.lo),str(self.hi)]


def iv(x):return x if isinstance(x,Interval) else Interval(x,x)


def abort_review():
    c0=F(267,500)
    q,m,c=s.symbols("q m c",real=True)
    ap,am=1-q/2+c*m/2,1-q/2-c*m/2
    equations=(ap**6+am**6-2*(1-q)**6,ap**6-am**6)
    # Automatic differentiation rather than the certificate's hand-coded Jacobian.
    derivative=s.Matrix(equations).jacobian((q,m))
    jac=s.lambdify((q,m,c),derivative.tolist(),modules="math")
    def step(qv,mv):
        a,b=1-qv/2+c0*mv/2,1-qv/2-c0*mv/2
        return a**6+b**6-2*(1-qv)**6,a**6-b**6
    def matmul(a,b):
        return [[sum((a[i][k]*b[k][j] for k in range(2)),iv(0))
                 for j in range(2)] for i in range(2)]
    center=(F(".5071460364747363"),F(".0465991307257153"))
    radii=(F(1,10**7),F(1,10**6))
    box=[Interval(x-r,x+r) for x,r in zip(center,radii)]
    image=step(*box)
    derivative2=matmul(jac(*image,iv(c0)),jac(*box,iv(c0)))
    coarse=((F(".78626"),F(".00801")),(F(".01135"),F(".99409")))
    assert all(derivative2[i][j].norm()<coarse[i][j] for i,j in product(range(2),repeat=2))
    second_center=step(*step(*center))
    residual=[abs(x-z) for x,z in zip(second_center,center)]
    assert max(residual)<F(1,10**15)
    margins=[radii[i]-residual[i]-sum(derivative2[i][j].norm()*radii[j] for j in range(2))
             for i in range(2)]
    assert margins[0]>F(1,10**8) and margins[1]>F(4,10**9)
    assert min(box[1].lo,image[1].lo)>F(3,100)
    # Independent 150-digit grid rather than the original 300-digit grid.
    den=10**150
    def outward(x):
        return Interval(F((x.lo.numerator*den)//x.lo.denominator,den),
                        F(-((-x.hi.numerator*den)//x.hi.denominator),den))
    def advance(qv,mv):
        mid=[(x.lo+x.hi)/2 for x in (qv,mv)]
        rad=[(x.hi-x.lo)/2 for x in (qv,mv)]
        middle=step(*mid)
        derivative=jac(qv,mv,iv(c0))
        error=[sum(derivative[i][j].norm()*rad[j] for j in range(2)) for i in range(2)]
        return tuple(outward(Interval(x-e,x+e)) for x,e in zip(middle,error))
    qi=mi=iv(1)
    prefix_minimum=F(1)
    for n in range(1,4097):
        qi,mi=advance(qi,mi)
        assert 0<mi.lo<=mi.hi<=qi.lo<=qi.hi<=1
        assert mi.lo>F(3,100)
        prefix_minimum=min(prefix_minimum,mi.lo)
        if n%1024==0:print(f"Independent interval entry check {n}/4096",flush=True)
    assert box[0].lo<qi.lo<=qi.hi<box[0].hi
    assert box[1].lo<mi.lo<=mi.hi<box[1].hi
    coarse_entry=(Interval(F(".5071460383"),F(".5071460385")),
                  Interval(F(".0465991795"),F(".0465991797")))
    assert all(x.lo<y.lo<=y.hi<x.hi for x,y in zip(coarse_entry,(qi,mi)))
    return {"jacobian_method":"SymPy automatic differentiation, independent interval arithmetic",
            "box_self_mapping_margins":list(map(str,margins)),
            "box_self_mapping_margins_decimal":list(map(float,margins)),
            "independent_grid_denominator":str(den),"entry_steps":4096,
            "entry_intervals":[qi.serialize(),mi.serialize()],
            "finite_prefix_mean_lower":str(prefix_minimum),
            "conclusion":"F²(B) strictly inside B; F(B) has m>3/100; 4096-step outward enclosure enters B, and entire finite prefix m>3/100. Therefore perfect-boundary inf m_n>3/100."}


def main():
    start=time.perf_counter()
    recovery=recovery_review()
    print("Independent recovery polynomial/Bernstein checks passed",flush=True)
    abort=abort_review()
    report={"all_passed":True,"recovery_extinction":recovery,"abort_persistence":abort,
            "elapsed_seconds":time.perf_counter()-start,
            "scope":"Bounded independent certificate review. No local candidate is treated as a global threshold; no cycle convergence, all-initial abort persistence, equal operation costs, or originality is inferred.",
            "must_fix":[],"suggestions":["Keep the common-input one-module ordering separate from recursively different backgrounds.",
             "Maintain the distinction between the certified point c=267/500 and a reversal interval.",
             "Keep the common-target gate permissions and equal preconfigured input comparison explicit."]}
    (HERE/"bounded_review.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"all_passed":True,"elapsed_seconds":report["elapsed_seconds"]},indent=2),flush=True)


if __name__=="__main__":main()
