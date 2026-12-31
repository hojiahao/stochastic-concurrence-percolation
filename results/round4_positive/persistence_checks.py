"""Exact constants supporting elementary persistence for b=3, c>49/75."""
from pathlib import Path
import json
import math
import sympy as s

q,t=s.symbols('q t', real=True)
f=3*q-s.Rational(9,2)*q*q+s.Rational(7,4)*q**3
cs=s.Rational(49,75)
assert s.factor(f-s.Rational(1,4))==(q-1)*(7*q*q-11*q+1)/4
# Only one stationary point is in [1/4,1]; it is a maximum.
stationary=s.solve(s.diff(f,q),q)
maximum=s.simplify(f.subs(q,stationary[0]))
assert maximum<s.Rational(5,8)
assert min(f.subs(q,s.Rational(1,4)),f.subs(q,1))==s.Rational(1,4)
assert f.subs(q,s.Rational(1,4))==s.Rational(127,256)
assert min(f.subs(q,s.Rational(1,4)),f.subs(q,s.Rational(13,20)))>s.Rational(49,100)
assert min(f.subs(q,s.Rational(49,100)),f.subs(q,s.Rational(13,20)))>s.Rational(49,100)
assert s.diff(f,q,2).subs(q,s.Rational(13,20))<0
derivative_endpoints=[s.diff(f,q).subs(q,v) for v in (s.Rational(49,100),s.Rational(13,20))]
assert all(-s.Rational(2,3)<v<0 for v in derivative_endpoints)
assert max(abs(s.Rational(49,100)-s.Rational(4,7)),abs(s.Rational(13,20)-s.Rational(4,7)))<s.Rational(1,10)
assert s.factor(f.subs(q,s.Rational(4,7))-s.Rational(4,7))==0

examples=[]
for cc in (s.Rational(327,500),s.Rational(33,50),s.Rational(7,10),s.Rational(4,5),s.Integer(1)):
    d=min(s.Rational(1,20),s.Rational(5,7)*(1-s.sqrt(cs/cc)))
    eta=d/12
    delta=s.sqrt(d/18)
    assert d>0 and eta<s.Rational(1,40)
    lam=3*cc*(s.Rational(5,7)-d/2)**2
    assert lam>1
    kk=0
    while s.Rational(2,3)**kk/s.Integer(10)>d/2:
        kk+=1
    NN=kk+2
    aa=3*cc/4
    epsilon=aa**(NN+1)*delta
    examples.append({'c':str(cc),'c_float':float(cc),'d':float(d),'delta':float(delta),
                     'N':NN,'lambda':float(lam),'epsilon':float(epsilon)})

report={
 'scope':'Declared available-input/all-success-abort b=3 moment kernel; c>49/75',
 'claim':'q0=m0=1 implies inf_n m_n >= epsilon(c)>0',
 'invariant_q_interval':['1/4','1'],
 'small_m_capture_interval':['49/100','13/20'],
 'f_global_maximum':str(maximum),
 'f_derivative_endpoints':list(map(str,derivative_endpoints)),
 'q_contraction_lipschitz_bound':'2/3',
 'd':'min(1/20, (5/7)*(1-sqrt((49/75)/c)))',
 'delta':'sqrt(d/18)',
 'N':'2 + least nonnegative k satisfying (2/3)^k / 10 <= d/2',
 'epsilon':'(3*c/4)^(N+1)*delta',
 'illustrative_constants_not_observed_values':examples,
 'novelty':'Not established; no global fixed-point convergence claimed.'
}
out=Path(__file__).resolve().parent/'persistence_certificate.json'
out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'exact_assertions':'passed','examples':examples},indent=2))
