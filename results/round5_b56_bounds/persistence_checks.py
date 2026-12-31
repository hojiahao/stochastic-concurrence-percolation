"""Exact rational two-step persistence certificates for b=5,6.

The certificate is uniform over c in [c_lower,1], not an assumption that full
trajectories are ordered in c. Perfect-boundary trajectories remain positive
without establishing a fixed point or cycle as a global attractor.
"""
from pathlib import Path
import json
import sympy as s

q,t=s.symbols('q t', real=True)
delta=s.Rational(1,100)
eta=s.Rational(1,1000)
gamma=s.Rational(1001,1000)
OUT=Path(__file__).resolve().parent


def certificate(poly, left, right):
    p=s.Poly(s.expand(poly.subs(q,left+(right-left)*t)),t)
    n=p.degree()
    vals=[s.factor(sum(p.nth(i)*s.binomial(j,i)/s.binomial(n,i)
                       for i in range(j+1))) for j in range(n+1)]
    assert all(v>0 for v in vals)
    reconstructed=sum(v*s.binomial(n,j)*t**j*(1-t)**(n-j)
                      for j,v in enumerate(vals))
    assert s.expand(reconstructed-p.as_expr())==0
    return {'interval':[str(left),str(right)], 'degree':n,
            'coefficients':list(map(str,vals)), 'minimum':str(min(vals))}


cases=[]
for b,c0,U in [(5,s.Rational(571,1000),s.Rational(14,25)),
               (6,s.Rational(27,50),s.Rational(11,20))]:
    f=s.expand(2*(1-q/2)**b-2*(1-q)**b)
    u_bound=2*sum(s.binomial(b,j)*(delta/2)**j for j in range(2,b+1,2))
    assert u_bound<eta
    capture=[certificate(U-eta-f,s.Rational(j,8),s.Rational(j+1,8)) for j in range(8)]
    multiplier=(b*c0)**2*((1-q/2)*(1-(f+eta)/2))**(b-1)
    growth=certificate(s.expand(multiplier-gamma),s.Integer(0),U)
    a=s.Rational(b)*c0/2**(b-1)
    epsilon=a**3*delta
    assert 0<a<1
    cases.append({'b':b,'c_interval':[str(c0),'1'],'delta':str(delta),'eta':str(eta),
                  'small_m_perturbation_bound':str(u_bound),
                  'q_upper_after_one_small_m_step':str(U),
                  'one_step_m_multiplier_lower':str(a),
                  'two_step_m_multiplier_lower':str(gamma),
                  'perfect_boundary_global_m_lower':str(epsilon),
                  'global_m_lower_decimal':float(epsilon),
                  'capture_certificates':capture,'two_step_growth_certificate':growth})

report={'protocol':'independent available-input/all-success-abort, rank-2 Bell states',
        'claim':'For each listed b and every c in its interval, q0=m0=1 implies inf_n m_n >= epsilon.',
        'cases':cases,
        'method':'uniform small-quality perturbation + certified two-step growth + low-excursion floor',
        'limitations':'No global attraction, exact threshold, cross-parameter trajectory monotonicity, or originality claimed.'}
(OUT/'persistence_certificate.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'exact_checks':'passed','cases':[{'b':x['b'],'c_interval':x['c_interval'],
                  'epsilon':x['perfect_boundary_global_m_lower'],
                  'epsilon_decimal':x['global_m_lower_decimal']} for x in cases]},indent=2))
