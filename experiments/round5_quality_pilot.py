"""Small-depth full-record quality pilot, exact Fractions and no truncation."""
from fractions import Fraction as F
from pathlib import Path
import csv
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.stochastic_tree import distribution_step, distribution_moments, moment_step

OUT=ROOT/"results"/"round5_b56_bounds"
cs=[F(107,200),F(27,50),F(11,20),F(111,200),F(113,200),F(571,1000)]
hs=[F(1,2),F(4,5),F(9,10),F(49,50)]
rows=[]
cases=0
for b in (5,6):
    for c in cs:
        previous={F(1):F(1)}
        for depth in (1,2):
            pq,pm=distribution_moments(previous)
            body=distribution_step((previous,)*b,c)
            root=distribution_step((previous,)*(b+1),c)
            for geometry,count,dist in (("bulk",b,body),("root",b+1,root)):
                q,m=distribution_moments(dist)
                assert sum(dist.values())==1
                assert (q,m)==moment_step(pq,pm,c,count)
                assert all(x is None or 0<=x<=1 for x in dist)
                for h in hs:
                    p=sum((weight for x,weight in dist.items()
                           if x is not None and x>=h),F(0))
                    assert 0<=p<=q and h*p<=m
                    rows.append({"b":b,"c":str(c),"depth":depth,"geometry":geometry,
                                 "concurrence_threshold":str(h),"fidelity_threshold":str((1+h)/2),
                                 "q_exact":str(q),"m_exact":str(m),"tail_exact":str(p),
                                 "q_float":float(q),"m_float":float(m),"tail_float":float(p),
                                 "support_atoms":len(dist),
                                 "records":"all herald and child quality records retained",
                                 "scope":"exact finite-depth probability; not an asymptotic tail theorem"})
                cases+=1
            previous=body
with (OUT/"quality_pilot.csv").open("w",newline="",encoding="utf-8") as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print(json.dumps({"exact_distribution_cases":cases,"threshold_rows":len(rows),
                  "c_055_depth2_bulk":[{k:r[k] for k in ("b","concurrence_threshold","fidelity_threshold","q_float","m_float","tail_float")}
                  for r in rows if r["c"]=="11/20" and r["depth"]==2 and r["geometry"]=="bulk"]},indent=2))
