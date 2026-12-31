"""Exact checks for branch increments and b=5/6 zero-quality backgrounds.

All decision inequalities use fractions. Float output is display only.
The finite background-orbit enclosure is not a full two-dimensional phase proof.
"""
from fractions import Fraction as R
from pathlib import Path
import json

import sympy as sp

ROOT = Path(__file__).resolve().parent


def enc(x):
    if isinstance(x, R):
        return {"exact": str(x), "display": float(x)}
    if isinstance(x, dict):
        return {k: enc(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [enc(v) for v in x]
    return x


def f(b, q):
    return 2*(1-q/2)**b-2*(1-q)**b


def derivative_interval(b, interval):
    lo, hi = interval
    # Subtracting independently enclosed powers is valid, though not optimal.
    return (-b*(1-lo/2)**(b-1)+2*b*(1-hi)**(b-1),
            -b*(1-hi/2)**(b-1)+2*b*(1-lo)**(b-1))


def f_interval(b, interval):
    lo, hi = interval
    dl, dh = derivative_interval(b, interval)
    if dh < 0:
        return f(b, hi), f(b, lo)
    if dl > 0:
        return f(b, lo), f(b, hi)
    return (2*(1-hi/2)**b-2*(1-lo)**b,
            2*(1-lo/2)**b-2*(1-hi)**b)


def within(inner, outer):
    return outer[0] <= inner[0] <= inner[1] <= outer[1]


def round_out(interval, denominator=10**30):
    lo, hi = interval
    lower = (lo.numerator*denominator)//lo.denominator
    upper = -((-hi.numerator*denominator)//hi.denominator)
    return R(lower, denominator), R(upper, denominator)


def capture(b, targets):
    enclosure = (R(1), R(1))
    trace = []
    for n in range(601):
        assert 0 <= enclosure[0] <= enclosure[1] <= 1
        trace.append({"depth": n, "q_interval": enclosure})
        for target in targets:
            if within(enclosure, target):
                return {"entry_depth": n, "target": target, "trace": trace}
        enclosure = round_out(f_interval(b, enclosure))
    raise AssertionError("Finite exact interval capture not obtained")


def product_moments(qs, ys):
    aa=bb=ee=R(1)
    for q,y in zip(qs,ys):
        assert 0 <= y <= q <= 1
        aa *= 1-q/2+y/2
        bb *= 1-q/2-y/2
        ee *= 1-q
    return aa+bb-2*ee, aa-bb, ee


def symbolic_increment():
    aa,bb,ee,q,y=sp.symbols("aa bb ee q y")
    Q=aa+bb-2*ee
    M=aa-bb
    an=(1-q/2+y/2)*aa
    bn=(1-q/2-y/2)*bb
    en=(1-q)*ee
    assert sp.expand(an+bn-2*en-((1-q/2)*Q+y*M/2+q*ee)) == 0
    assert sp.expand(an-bn-((1-q/2)*M+y*Q/2+y*ee)) == 0
    assert sp.expand(an-bn-M-(-q*M/2+y*Q/2+y*ee)) == 0
    # Independent non-identical examples, without assuming a common quality.
    examples=[]
    for qs,ys in [([R(1,3),R(4,5)],[R(1,7),R(2,5)]),
                  ([R(1),R(1)],[R(0),R(0)]),
                  ([R(1,3),R(1,3)],[R(0),R(0)])]:
        qo,mo,eo=product_moments(qs,ys)
        qn,yn=R(2,3),R(1,4)
        qout,mout,eout=product_moments(qs+[qn],ys+[yn])
        assert qout == (1-qn/2)*qo+yn*mo/2+qn*eo
        assert mout == (1-qn/2)*mo+yn*qo/2+yn*eo
        assert eout == (1-qn)*eo
        examples.append({"inputs_q":qs,"inputs_y":ys,"old":(qo,mo,eo),"new":(qout,mout,eout)})
    counter=[]
    for q0 in (R(1),R(1,3)):
        old=product_moments([q0,q0],[R(0),R(0)])
        new=product_moments([q0,q0,R(1)],[R(0),R(0),R(1)])
        assert old[:2] == (R(1,2),R(0))
        counter.append({"input_q":q0,"old_Q_M_E":old,"after_perfect_input":new})
    assert counter[0]["after_perfect_input"][1] == R(1,4)
    assert counter[1]["after_perfect_input"][1] == R(25,36)
    return {"symbolic_identities_passed":3,"nonidentical_examples":examples,"need_all_empty_counterexample":counter}


def certify_backgrounds():
    c_lo,c_hi=R(27,50),R(111,200)
    i5=(R(4544932,10**7),R(4544934,10**7))
    fi5=f_interval(5,i5)
    di5=derivative_interval(5,i5)
    assert within(fi5,i5)
    assert -R(9,10) < di5[0] <= di5[1] < 0
    lam5=(5*c_lo*(1-i5[1]/2)**4,5*c_hi*(1-i5[0]/2)**4)
    assert 0 < lam5[0] <= lam5[1] < R(99,100)
    i6=(R(31817,10**5),R(31818,10**5))
    j6=(R(5062436,10**7),R(5062512,10**7))
    fi6,fj6=f_interval(6,i6),f_interval(6,j6)
    assert within(fi6,j6) and within(fj6,i6)
    assert i6[1] < j6[0]
    di6,dj6=derivative_interval(6,i6),derivative_interval(6,j6)
    assert di6[1] < 0 and dj6[1] < 0
    tangent=(di6[1]*dj6[1],di6[0]*dj6[0])
    assert 0 < tangent[0] <= tangent[1] < R(4,5)
    lam6=((6*c_lo)**2*((1-i6[1]/2)*(1-j6[1]/2))**5,
          (6*c_hi)**2*((1-i6[0]/2)*(1-j6[0]/2))**5)
    assert R(41,40) < lam6[0] <= lam6[1]
    # Frozen-background controls are derivatives, not new physical protocols.
    ratio_fixed=(R(6,5)*(1-i5[1]/2),R(6,5)*(1-i5[0]/2))
    ratio_cycle=(R(36,25)*(1-i6[1]/2)*(1-j6[1]/2),
                 R(36,25)*(1-i6[0]/2)*(1-j6[0]/2))
    assert 0 < ratio_fixed[0] <= ratio_fixed[1] < 1
    assert 0 < ratio_cycle[0] <= ratio_cycle[1] < 1
    assert i6[1] < R(1,3) < j6[0]
    return {
        "common_c_interval":(c_lo,c_hi),
        "b5":{"I":i5,"f_I":fi5,"derivative_I":di5,"transverse_multiplier":lam5,
              "rational_orbit_capture":capture(5,[i5])},
        "b6":{"I":i6,"J":j6,"f_I":fi6,"f_J":fj6,"derivative_I":di6,"derivative_J":dj6,
              "two_step_tangent_multiplier":tangent,"two_step_transverse_multiplier":lam6,
              "rational_orbit_capture":capture(6,[i6,j6])},
        "frozen_background_response_ratio_6_over_5":{
            "one_step_at_b5_fixed_background":ratio_fixed,
            "two_steps_at_b6_periodic_background":ratio_cycle,
            "interpretation":"Only a fixed-background linear-response comparison; not five-input dynamics on its own self-consistent orbit."},
        "scope":"exact interval proof of local background structure; full q,m global conclusions use separate round5 certificates"
    }


if __name__ == "__main__":
    result={"increments":symbolic_increment(),"backgrounds":certify_backgrounds()}
    (ROOT/"mechanism_certificate.json").write_text(json.dumps(enc(result),ensure_ascii=False,indent=2),encoding="utf-8")
    concise={"status":"all exact checks passed"}
    for key in ("b5","b6"):
        val=result["backgrounds"][key]
        concise[key]={k:v for k,v in val.items() if k!="rational_orbit_capture"}
        concise[key]["axis_capture_depth"]=val["rational_orbit_capture"]["entry_depth"]
    print(json.dumps(enc(concise),ensure_ascii=False,indent=2))
