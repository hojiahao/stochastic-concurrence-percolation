"""High-precision finite-depth illustration at the certified common c=0.55.

Proofs are in round5_b56_bounds; these trajectories illustrate their meaning.
"""
from pathlib import Path
from math import comb
import csv
import json
import mpmath as mp

mp.mp.dps=80
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"/"round5_b56_bounds"
c=mp.mpf(11)/20
even_depths={8,32,128,512,2048,8192}
depths={1}|even_depths|{n-1 for n in even_depths}
persistence=json.loads((OUT/"persistence_certificate.json").read_text(encoding="utf-8"))
b6_case=next(x for x in persistence["cases"] if x["b"]==6)
b6_lower=mp.mpf(b6_case["perfect_boundary_global_m_lower"])
rows=[]
for b in (5,6):
    q=m=mp.mpf(1)
    for n in range(1,max(depths)+1):
        A=1-q/2
        d=c*m/2
        Q=2*sum(comb(b,j)*A**(b-j)*d**j for j in range(0,b+1,2))-2*(1-q)**b
        M=2*sum(comb(b,j)*A**(b-j)*d**j for j in range(1,b+1,2))
        assert 0<M<=Q<=1
        if b==6:
            assert M>=b6_lower
        q,m=Q,M
        if n in depths:
            rows.append({"b":b,"c":"11/20","depth":n,
                         "presence_q":mp.nstr(q,35),
                         "unconditional_mean_m":mp.nstr(m,35),
                         "conditional_mean_m_over_q":mp.nstr(m/q,35),
                         "precision_decimal_digits":mp.mp.dps,
                         "scope":"finite-depth numerical illustration; separate exact certificates establish asymptotic claims"})
with (OUT/"depth_probe.csv").open("w",newline="",encoding="utf-8") as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
print(json.dumps({"c":"0.55","precision_digits":mp.mp.dps,
                  "last_depth_pair":[r for r in rows if r["depth"]>=8191]},indent=2))
