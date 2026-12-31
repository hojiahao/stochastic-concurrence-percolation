"""Small, discriminating failure-rule audit, no broad parameter scan.

All variants have the same labelled input permissions and no retries. Required
checks all input presences BEFORE performing any local purification operation.
Exact shallow enumeration counts only operations actually executed. Long runs
use 80-digit stable moments, with small positive values saved logarithmically.
"""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb
from pathlib import Path
import csv
import json
import sys
import time
import mpmath as mp

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.protocol_variants import required_moment_step, sequential_moment_step
from src.stochastic_tree import moment_step_stable

OUT=Path(__file__).resolve().parent
PROTOCOLS=('required','available_abort','sequential_recovery')
CASES=tuple((3,c) for c in (F(16,25),F(49,75),F(67,100),F(4,5)))+tuple(
    (b,c) for b in (5,6) for c in (F(27,50),F(11,20),F(111,200)))+((6,F(267,500)),)
DEPTHS=(1,2,4,8,31,32,127,128,511,512,1023,1024,2047,2048,4095,4096)
WINDOW=32
mp.mp.dps=80


def step(q,m,c,b,protocol):
    y=c*m
    if protocol=='available_abort':
        a,t=1-q/2,y/2
        even=sum(comb(b,j)*a**(b-j)*t**j for j in range(0,b+1,2))
        odd=sum(comb(b,j)*a**(b-j)*t**j for j in range(1,b+1,2))
        return 2*even-2*(1-q)**b,2*odd
    if protocol=='required':
        even=sum(comb(b,j)*q**(b-j)*y**j for j in range(0,b+1,2))/2**(b-1)
        odd=sum(comb(b,j)*q**(b-j)*y**j for j in range(1,b+1,2))/2**(b-1)
        return even,odd
    qa,ma=q*0,m*0
    for _ in range(b):
        # Nonnegative event partition for q avoids avoidable cancellation.
        qa,ma=qa*(1-q)+(1-qa)*q+(qa*q+ma*y)/2,ma*(1-q/2)+y*(1-qa/2)
    return qa,ma


def cost(q,m,c,b,protocol):
    y=c*m
    if protocol=='available_abort':
        ops=q*sum(step(q,m,c,j,protocol)[0] for j in range(1,b))
        touched=1-(1-q)**b+ops
    elif protocol=='required':
        # q^(b-j) times the all-present j-input success event.
        ops=sum(q**(b-j)*step(q,m,c,j,protocol)[0] for j in range(1,b))
        touched=q**b+ops
    else:
        qa,ma,ops=q*0,m*0,q*0
        for _ in range(b):
            ops+=qa*q
            qa,ma=qa*(1-q)+(1-qa)*q+(qa*q+ma*y)/2,ma*(1-q/2)+y*(1-qa/2)
        touched=b*q
    Q,_=step(q,m,c,b,protocol)
    return ops,touched,touched-Q,b*q-touched


@lru_cache(maxsize=None)
def exact_config(xs,c,protocol):
    n=sum(x is not None for x in xs)
    if protocol=='required' and n<len(xs):
        return {None:F(1)},(F(0),F(0),F(0),F(n)),1
    present=tuple(c*x for x in xs if x is not None)
    out=defaultdict(F)
    totals=[F(0)]*4
    paths=0
    def finish(acc,weight,ops,touched,unused):
        nonlocal paths
        if not weight:
            return
        paths+=1
        out[acc]+=weight
        values=(ops,touched,touched-int(acc is not None),unused)
        assert values[2]+values[3]+int(acc is not None)==n
        for j,v in enumerate(values): totals[j]+=weight*v
    def walk(i,acc,weight,ops,touched):
        if i==n:
            finish(acc,weight,ops,touched,0)
            return
        x=present[i]
        if acc is None:
            walk(i+1,x,weight,ops,touched+1)
        else:
            p=(1+acc*x)/2
            walk(i+1,(acc+x)/(1+acc*x),weight*p,ops+1,touched+1)
            if protocol=='sequential_recovery':
                walk(i+1,None,weight*(1-p),ops+1,touched+1)
            else:
                finish(None,weight*(1-p),ops+1,touched+1,n-i-1)
    walk(0,None,F(1),0,0)
    assert sum(out.values(),F(0))==1
    return dict(out),tuple(totals),paths


def exact_law(law,c,b,protocol):
    out=defaultdict(F)
    costs=[F(0)]*4
    configs=paths=0
    for config in product(tuple(law.items()),repeat=b):
        weight=F(1)
        for _,p in config: weight*=p
        if not weight: continue
        configs+=1
        result,consumed,count=exact_config(tuple(x for x,_ in config),c,protocol)
        paths+=count
        for x,p in result.items(): out[x]+=weight*p
        for j,v in enumerate(consumed): costs[j]+=weight*v
    return dict(out),tuple(costs),configs,paths


def moments(law):
    return (sum((p for x,p in law.items() if x is not None),F(0)),
            sum((x*p for x,p in law.items() if x is not None),F(0)))


def num(x): return mp.mpf(x.numerator)/x.denominator
def show(x): return mp.nstr(x,45) if isinstance(x,mp.mpf) else str(x)


def encode_positive(row,name,x):
    assert x>=0
    if x==0:
        row[name]='0';row['log10_'+name]='-inf'
    else:
        lg=mp.log10(x)
        row[name]=show(x) if lg>=-1000 else ''
        row['log10_'+name]=show(lg)


def write_csv(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
        w.writerows({k:show(v) for k,v in row.items()} for row in rows)


def main():
    started=time.perf_counter()
    shallow,trace,windows=[],[],[]
    exact_totals={'configurations':0,'terminal_paths':0}
    max_kernel_difference=mp.mpf(0)
    # Mixed presence and quality is a common physical input law for all rules.
    cases=[]
    for b in (3,5,6):
        cf=F(49,75) if b==3 else F(11,20)
        cases.append((f'perfect_b{b}',b,cf,{F(1):F(1)}))
        cases.append((f'mixed_b{b}',b,cf,{None:F(1,3),F(1,4):F(1,3),F(3,4):F(1,3)}))
    for protocol in PROTOCOLS:
        law,*_=exact_law({F(1):F(1)},F(49,75),3,protocol)
        cases.append((f'actual_depth1_{protocol}',3,F(49,75),law))
    gate_checks=0
    for label,b,cf,law in cases:
        q,m=moments(law)
        outputs={}
        for protocol in PROTOCOLS:
            result,consumed,configs,paths=exact_law(law,cf,b,protocol)
            Q,M=moments(result)
            assert (Q,M)==step(q,m,cf,b,protocol)
            assert consumed==cost(q,m,cf,b,protocol)
            source={'required':required_moment_step,'available_abort':moment_step_stable,
                    'sequential_recovery':sequential_moment_step}[protocol]
            assert (Q,M)==source(q,m,cf,b)
            outputs[protocol]=(result,Q,M)
            row=dict(case=label,b=b,c=cf,protocol=protocol,input_q=q,input_m=m,
                output_q=Q,output_m=M,configured_input_slots=b,
                expected_available=b*q,purification_operations=consumed[0],
                inputs_touched=consumed[1],destroyed_by_operations=consumed[2],
                unused_discarded=consumed[3],configurations=configs,terminal_paths=paths)
            for h in (F(1,4),F(1,2),F(9,10)):
                row['tail_'+str(h)]=sum((p for x,p in result.items() if x is not None and x>=h),F(0))
            shallow.append(row)
            exact_totals['configurations']+=configs;exact_totals['terminal_paths']+=paths
        for field in (1,2):
            assert outputs['required'][field]<=outputs['available_abort'][field]<=outputs['sequential_recovery'][field]
        for h in (F(1,4),F(1,2),F(9,10)):
            vals=[sum((p for x,p in outputs[pn][0].items() if x is not None and x>=h),F(0)) for pn in PROTOCOLS]
            assert vals[0]<=vals[1]<=vals[2];gate_checks+=1
    final_values={}
    for b,cf in CASES:
        c=num(cf)
        for protocol in PROTOCOLS:
            q=m=mp.mpf(1)
            history=[(q,m)]
            for depth in range(1,max(DEPTHS)+1):
                oldq,oldm=q,m
                q,m=step(q,m,c,b,protocol)
                assert 0<=m<=q<=1
                if depth in DEPTHS:
                    ops,used,destroyed,unused=cost(oldq,oldm,c,b,protocol)
                    row=dict(b=b,c=str(cf),protocol=protocol,depth=depth,parity=depth%2)
                    encode_positive(row,'q',q);encode_positive(row,'m',m)
                    row['conditional_mean']=show(m/q) if q else ''
                    encode_positive(row,'purification_operations',ops)
                    encode_positive(row,'inputs_touched',used)
                    trace.append(row)
                history.append((q,m))
                if depth in (512,1024,2048,4096):
                    for parity in (0,1):
                        vals=[(k,history[k]) for k in range(depth-WINDOW+1,depth+1) if k%2==parity]
                        qvals=[x[0] for _,x in vals];mvals=[x[1] for _,x in vals]
                        residual=max(max(abs(history[k][j]-history[k-2][j]) for j in (0,1)) for k,_ in vals)
                        row=dict(b=b,c=str(cf),protocol=protocol,window_end=depth,
                                 parity=parity,window_depths=WINDOW,points=len(vals))
                        for key,value in [('q_min',min(qvals)),('q_max',max(qvals)),
                                          ('m_min',min(mvals)),('m_max',max(mvals)),
                                          ('two_step_residual',residual)]:
                            encode_positive(row,key,value)
                        windows.append(row)
            final_values[b,str(cf),protocol]=(q,m)
    comparison=[]
    for b,cf in CASES:
        qa,ma=final_values[b,str(cf),'available_abort']
        qs,ms=final_values[b,str(cf),'sequential_recovery']
        comparison.append(dict(b=b,c=str(cf),depth=max(DEPTHS),abort_q=qa,abort_m=ma,
                               sequential_q=qs,sequential_m=ms,
                               sequential_minus_abort_q=qs-qa,
                               sequential_minus_abort_m=ms-ma))
    # Recheck arbitrary-precision implementation against maintained source code
    # at nondegenerate rational inputs, not by repeating the long sweep.
    for b in (3,5,6):
        for cf,q,m in ((F(11,20),F(2,3),F(1,3)),(F(49,75),F(1),F(1))):
            for protocol,source in (('required',required_moment_step),
                    ('available_abort',moment_step_stable),('sequential_recovery',sequential_moment_step)):
                assert step(q,m,cf,b,protocol)==source(q,m,cf,b)
    write_csv('shallow_exact_consumption.csv',shallow)
    write_csv('finite_depth_moments.csv',trace)
    write_csv('parity_window_diagnostics.csv',windows)
    write_csv('sequential_vs_abort_final.csv',comparison)
    audit=dict(precision_decimal_digits=80,cases=len(CASES),protocols=list(PROTOCOLS),
        max_depth=max(DEPTHS),checkpoints=list(DEPTHS),window_length=WINDOW,
        shallow_cases=len(shallow),exact_totals=exact_totals,
        common_input_tail_order_checks=gate_checks,trace_rows=len(trace),window_rows=len(windows),
        source_kernel_rational_checks=18,all_assertions_passed=True,
        additional_discriminating_case='b=6,c=.534 selected from existing round2 evidence to test whether single-module ordering survives recursion; not a new grid scan.',
        logarithmic_reporting='Positive values below 1e-1000 have blank linear field and a finite log10 field; never replaced by zero.',
        new_resource_generation=False,retries=False,required_presence_check_before_gates=True,
        statistical_claim='Deterministic finite-depth results; no sampling uncertainty or inferred phase boundary.',
        runtime_seconds=time.perf_counter()-started)
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2))
    print('Final sequential minus abort means:')
    for row in comparison: print(row['b'],row['c'],show(row['sequential_minus_abort_m']))


if __name__=='__main__':main()
