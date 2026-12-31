"""Directed-interval finite-depth counterexample to a global mean ordering.

No threshold claim. One point chosen from the existing round-2 scan. Interval
precision prevents wrapping of the six sequential within-node updates.
"""
from math import comb
from pathlib import Path
import json
import time
import mpmath as mp

OUT=Path(__file__).resolve().parent
mp.iv.dps=1500
mp.mp.dps=60


def step(q,m,c,protocol):
    y=c*m
    if protocol=='available_abort':
        a,t=1-q/2,y/2
        return (2*sum(comb(6,j)*a**(6-j)*t**j for j in (0,2,4,6))-2*(1-q)**6,
                2*sum(comb(6,j)*a**(6-j)*t**j for j in (1,3,5)))
    qa=ma=mp.iv.mpf(0)
    for _ in range(6):
        qa,ma=qa*(1-q)+(1-qa)*q+(qa*q+ma*y)/2,ma*(1-q/2)+y*(1-qa/2)
    return qa,ma


def main():
    started=time.perf_counter()
    c=mp.iv.mpf(267)/500
    states={}
    for protocol in ('available_abort','sequential_recovery'):
        q=m=mp.iv.mpf(1)
        for depth in range(256):
            q,m=step(q,m,c,protocol)
            assert q.a>=0 and q.b<=1 and m.a>=0 and m.b<=q.a
        states[protocol]=(q,m)
    # Simple rational outer bounds, rather than unrounded decimal displays.
    ma=states['available_abort'][1]
    ms=states['sequential_recovery'][1]
    assert ma.a>mp.iv.mpf(6201451)/100000000
    assert ma.b<mp.iv.mpf(6201452)/100000000
    assert ms.a>mp.iv.mpf(4732051)/100000000
    assert ms.b<mp.iv.mpf(4732052)/100000000
    assert ma.a>mp.iv.mpf(3)/50 and ms.b<mp.iv.mpf(1)/20
    result=dict(b=6,c_exact='267/500',depth=256,perfect_boundary=True,
        interval_precision_decimal_digits=mp.iv.dps,
        available_abort_mean_outer_rational_interval=['6201451/100000000','6201452/100000000'],
        sequential_mean_outer_rational_interval=['4732051/100000000','4732052/100000000'],
        strict_separation='M_available_abort > 3/50 > 1/20 > M_sequential',
        interval_widths={p:mp.nstr(mp.mpf(v[1].delta),20) for p,v in states.items()},
        all_assertions_passed=True,runtime_seconds=time.perf_counter()-started,
        scope='Finite-depth mean counterexample only; no infinite-depth phase boundary or quality-tail inference.')
    (OUT/'finite_depth_interval_order.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
