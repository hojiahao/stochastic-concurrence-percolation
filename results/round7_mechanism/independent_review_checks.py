"""Independent exact polynomial review; does not import mechanism_checks.py."""
from fractions import Fraction
from math import comb
from pathlib import Path
import json
import sympy as s

ROOT = Path(__file__).resolve().parent
q, x, c, m = s.symbols('q x c m')


def decode(value):
    if isinstance(value, dict) and 'exact' in value:
        return s.Rational(value['exact'])
    if isinstance(value, dict):
        return {k: decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v) for v in value]
    return value


def bernstein(poly, interval):
    lo, hi = interval
    p = s.Poly(s.expand(poly.subs(q, lo+(hi-lo)*x)), x)
    degree = p.degree()
    if degree is s.S.NegativeInfinity:
        return [s.Integer(0)]
    powers = [p.nth(i) for i in range(degree+1)]
    return [sum(powers[j]*s.Rational(comb(k, j), comb(degree, j))
                for j in range(k+1)) for k in range(degree+1)]


def certify_bounds(poly, domain, bounds):
    lo, hi = bounds
    lower = bernstein(poly-lo, domain)
    upper = bernstein(hi-poly, domain)
    assert min(lower+upper) >= 0
    return len(lower)+len(upper)


def main():
    cert = decode(json.loads((ROOT/'mechanism_certificate.json').read_text(encoding='utf-8')))
    data = cert['backgrounds']
    clo, chi = data['common_c_interval']
    count, steps = 0, 0
    formulas = {}
    for b in (5, 6):
        # Reconstruct the zero-axis map and linearized quality from the full kernel.
        ap, am = 1-q/2+c*m/2, 1-q/2-c*m/2
        Q, M = s.expand(ap**b+am**b-2*(1-q)**b), s.expand(ap**b-am**b)
        f = Q.subs(m, 0)
        fp = s.diff(f, q)
        L = s.diff(M, m).subs(m, 0)
        assert s.expand(L-b*c*(1-q/2)**(b-1)) == 0
        assert s.diff(Q, m).subs(m, 0) == 0
        assert s.diff(M, q).subs(m, 0) == 0
        formulas[b] = f, fp, L
        d = data[f'b{b}']
        intervals = [d['I']] if b == 5 else [d['I'], d['J']]
        image_keys = ['f_I'] if b == 5 else ['f_I', 'f_J']
        deriv_keys = ['derivative_I'] if b == 5 else ['derivative_I', 'derivative_J']
        for domain, ikey, dkey in zip(intervals, image_keys, deriv_keys):
            count += certify_bounds(f, domain, d[ikey])
            count += certify_bounds(fp, domain, d[dkey])
            assert d[dkey][1] < 0
            assert d[ikey] == [f.subs(q, domain[1]), f.subs(q, domain[0])]
        if b == 5:
            assert d['I'][0] <= d['f_I'][0] <= d['f_I'][1] <= d['I'][1]
            assert -s.Rational(9, 10) < d['derivative_I'][0]
            values = [L.subs({q:d['I'][1],c:clo}), L.subs({q:d['I'][0],c:chi})]
            assert values == d['transverse_multiplier']
            assert 0 < values[0] <= values[1] < s.Rational(99,100)
        else:
            assert d['J'][0] <= d['f_I'][0] <= d['f_I'][1] <= d['J'][1]
            assert d['I'][0] <= d['f_J'][0] <= d['f_J'][1] <= d['I'][1]
            di, dj = d['derivative_I'], d['derivative_J']
            tangent = [di[1]*dj[1],di[0]*dj[0]]
            assert tangent == d['two_step_tangent_multiplier']
            assert 0 < tangent[0] <= tangent[1] < s.Rational(4,5)
            transverse = [L.subs({q:d['I'][1],c:clo})*L.subs({q:d['J'][1],c:clo}),
                          L.subs({q:d['I'][0],c:chi})*L.subs({q:d['J'][0],c:chi})]
            assert transverse == d['two_step_transverse_multiplier']
            assert transverse[0] > s.Rational(41,40)
        trace = d['rational_orbit_capture']['trace']
        assert trace[0]['q_interval'] == [1,1]
        assert len(trace)-1 == d['rational_orbit_capture']['entry_depth']
        for old, new in zip(trace[:-1],trace[1:]):
            assert new['depth'] == old['depth']+1
            # Independently certify the complete polynomial image lies inside
            # the next supplied interval, without reusing endpoint-rounding code.
            count += certify_bounds(f, old['q_interval'],new['q_interval'])
            steps += 1
        last, target = trace[-1]['q_interval'], d['rational_orbit_capture']['target']
        assert target[0] <= last[0] <= last[1] <= target[1]
        assert target in intervals
    # General append identity: E is distinct from failed-module probability.
    A, B, E, qn, y = s.symbols('A B E qn y')
    Qold, Mold = A+B-2*E, A-B
    Qnew = A*(1-qn/2+y/2)+B*(1-qn/2-y/2)-2*E*(1-qn)
    Mnew = A*(1-qn/2+y/2)-B*(1-qn/2-y/2)
    assert s.expand(Qnew-((1-qn/2)*Qold+y*Mold/2+qn*E)) == 0
    assert s.expand(Mnew-Mold-(-qn*Mold/2+y*Qold/2+y*E)) == 0
    d5, d6 = data['b5'], data['b6']
    ratios = data['frozen_background_response_ratio_6_over_5']
    fixed = [s.Rational(6,5)*(1-d5['I'][1]/2),s.Rational(6,5)*(1-d5['I'][0]/2)]
    cycle = [s.Rational(36,25)*(1-d6['I'][1]/2)*(1-d6['J'][1]/2),
             s.Rational(36,25)*(1-d6['I'][0]/2)*(1-d6['J'][0]/2)]
    assert fixed == ratios['one_step_at_b5_fixed_background']
    assert cycle == ratios['two_steps_at_b6_periodic_background']
    assert max(fixed+cycle) < 1
    output = dict(all_checks_passed=True, independent_capture_transitions=steps,
                  bernstein_nonnegative_coefficients=count,
                  b5_axis_capture_depth=d5['rational_orbit_capture']['entry_depth'],
                  b6_axis_capture_depth=d6['rational_orbit_capture']['entry_depth'],
                  full_perfect_boundary_proof_claimed=False)
    (ROOT/'independent_review_certificate.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps(output,indent=2))


if __name__ == '__main__':
    main()
