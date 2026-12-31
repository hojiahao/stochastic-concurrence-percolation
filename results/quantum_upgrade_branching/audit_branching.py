"""Bounded exploratory audit of the declared abort-on-conflict moment map.

No result in this file is an asymptotic phase certificate. The transverse
exponent is sampled on the zero-quality axis reached from q0=1.
"""
from __future__ import annotations
import csv, json, math, sys, time, hashlib
from pathlib import Path
import numpy as np
import mpmath as mp

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.stochastic_tree import moment_step, moment_step_stable
OUT=Path(__file__).resolve().parent
BRANCHES=np.array(list(range(2,41))+[60,100],dtype=int)
CHECKS=(8192,32768)
FOCUS=(3,6,10,20,25,30,40,100)

def write_csv(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)

def axis_step(q,b):
    # Equivalent to 2*(1-q/2)**b-2*(1-q)**b, also for q << eps.
    with np.errstate(divide='ignore',invalid='ignore'):
        la=np.log1p(-q/2)
        return -2*np.exp(b*la)*np.expm1(b*np.log1p(-q/(2-q)))

def axis_derivative(q,b):
    with np.errstate(divide='ignore',invalid='ignore'):
        return b*np.exp((b-1)*np.log1p(-q/2))*(2*np.exp((b-1)*np.log1p(-q/(2-q)))-1)

def logmean_step(q,lm,c,b):
    """Exact algebraic float map, switching only below m=exp(-300).

    For the very small branch, omitted O(m**2) terms are below float precision.
    The linear log update avoids irreversible underflow and allows recovery.
    """
    small=lm < -300
    m=np.minimum(q,np.exp(np.maximum(lm,-745)))
    s=c*m
    ap=1-(q-s)/2
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        lp=b*np.log1p(-(q-s)/2)
        # At q=1 the second ratio is exactly one; roundoff can produce 1+ulp.
        lr=b*np.log1p(-np.minimum(1,s/ap))
        le=b*np.log1p(-np.minimum(1,(q+s)/(2*ap)))
        mm=-np.exp(lp)*np.expm1(lr)
        qq=np.exp(lp)*(-2*np.expm1(le)+np.expm1(lr))
        out_lm=np.log(mm)
        linear=lm+np.log(c)+np.log(b)+(b-1)*np.log1p(-q/2)
    out_lm=np.where(small,linear,out_lm)
    qq=np.where(small,axis_step(q,b),qq)
    qq=np.clip(qq,0,1)
    with np.errstate(divide='ignore'):
        out_lm=np.minimum(out_lm,np.log(qq))
    return qq,out_lm,small

def candidate_period(tail,tol=1e-11,maxp=256):
    for p in range(1,maxp+1):
        if np.max(np.abs(tail[p:]-tail[:-p])) < tol:
            return p
    return 0

def validate():
    rng=np.random.default_rng(20261231)
    errors=[]
    for b in (2,3,6,20,100):
        for k in range(15):
            q=1. if k<3 else float(rng.uniform(.001,.999));m=float(rng.uniform(.001,1)*q);c=float(rng.uniform(.01,.999))
            Q,L,_=logmean_step(np.array(q),np.array(math.log(m)),np.array(c),np.array(b))
            with mp.workdps(90):
                qr,mr,cr=map(mp.mpf,(q,m,c))
                qmp,mmp=moment_step(qr,mr,cr,b)
                errors.append({'b':b,'q_error':abs(float(Q)-float(qmp)),
                    'm_relative_error':abs(math.exp(float(L))-float(mmp))/max(float(mmp),1e-300)})
    # Specific counterexample to the naive subtraction implementation.
    naive=float(moment_step(1.,0.,.5,100)[0]);stable=float(axis_step(np.array(1.),100))
    expected=2.**(-99)
    # It is the second axis step, not q=1, where naive subtraction vanishes.
    next_naive=float(moment_step(stable,0.,.5,100)[0])
    next_stable=float(axis_step(np.array(stable),100))
    assert max(x['q_error'] for x in errors)<1e-13
    assert max(x['m_relative_error'] for x in errors)<1e-12
    result={'validation_cases':len(errors),'max_q_abs_error':max(x['q_error'] for x in errors),
      'max_m_relative_error':max(x['m_relative_error'] for x in errors),
      'b100_axis_first_naive':naive,'b100_axis_first_stable':stable,'b100_expected_first':expected,
      'b100_axis_second_naive':next_naive,'b100_axis_second_stable':next_stable,
      'logmean_linear_switch':-300,'validation_precision_dps':90}
    (OUT/'kernel_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result

def axis_audit():
    q=np.ones(len(BRANCHES)); history=np.empty((CHECKS[-1]+1,len(BRANCHES)));history[0]=q
    for n in range(1,CHECKS[-1]+1):
        q=axis_step(q,BRANCHES);history[n]=q
    rows=[];samples=[]
    for n in CHECKS:
        tail=history[n//2:n]  # q_j before the update, N=n/2 samples.
        for i,b in enumerate(BRANCHES):
            x=tail[:,i];d=axis_derivative(x,int(b))
            with np.errstate(divide='ignore'):
                ll=np.log(np.abs(d))
            logL=np.log(b)+(b-1)*np.log1p(-x/2)
            half=len(x)//2
            rows.append({'b':int(b),'depth':n,'burn_in':n//2,'sample_count':len(x),
              'q_min':float(x.min()),'q_max':float(x.max()),'period_candidate':candidate_period(x[-4096:]),
              'period_tolerance':1e-11,'period_max_checked':256,
              'axis_lyapunov_estimate':float(np.mean(ll)),
              'axis_lyapunov_first_half':float(np.mean(ll[:half])),
              'axis_lyapunov_second_half':float(np.mean(ll[half:])),
              'roundoff_limited_derivative_fraction':float(np.mean(np.abs(d)<1e-13)),
              'c_lin_sampled':float(np.exp(-np.mean(logL))),
              'c_lin_first_half':float(np.exp(-np.mean(logL[:half]))),
              'c_lin_second_half':float(np.exp(-np.mean(logL[half:]))),
              'last_q':float(history[n,i])})
    for i,b in enumerate(BRANCHES):
        for n in range(CHECKS[-1]-128,CHECKS[-1]+1):
            samples.append({'b':int(b),'depth':n,'q':history[n,i]})
    write_csv('axis_diagnostics.csv',rows);write_csv('axis_tail.csv',samples)
    return rows,history

def survival_audit():
    cs=np.linspace(0,1,101)
    b=BRANCHES[:,None];c=cs[None,:]
    q=np.ones((len(BRANCHES),len(cs)));lm=np.zeros_like(q)
    rows=[];snap={};switch=np.zeros_like(q,dtype=int)
    windows={N:{'min':np.full_like(q,np.inf),'max':np.full_like(q,-np.inf),
       'logsum':np.full_like(q,-np.inf),'sumlog':np.zeros_like(q),'count':0} for N in CHECKS}
    for n in range(1,CHECKS[-1]+1):
        q,lm,small=logmean_step(q,lm,c,b);switch+=small
        assert np.all(np.isfinite(q)) and np.all(~np.isnan(lm)),(n,'non-finite scan')
        for N in CHECKS:
            if N-2048<n<=N:
                w=windows[N];w['min']=np.minimum(w['min'],lm);w['max']=np.maximum(w['max'],lm)
                w['logsum']=np.logaddexp(w['logsum'],lm);w['sumlog']+=lm;w['count']+=1
        if n in (4096,8192,16384,32768):
            snap[n]=(q.copy(),lm.copy())
        if n in CHECKS:
            old=snap[n//2][1]
            for i,bi in enumerate(BRANCHES):
                for j,cj in enumerate(cs):
                    slope=float((lm[i,j]-old[i,j])/(n/2)) if cj>0 else float('-inf')
                    rows.append({'b':int(bi),'c':float(cj),'depth':n,'presence_q':float(q[i,j]),
                      'log_mean_m':float(lm[i,j]),'mean_m':float(np.exp(lm[i,j])),
                      'logmean_slope_over_last_half':slope,'log_switch_steps':int(switch[i,j]),
                      'tail_window':windows[n]['count'],'tail_min_log_m':float(windows[n]['min'][i,j]),
                      'tail_max_log_m':float(windows[n]['max'][i,j]),
                      'tail_log_arithmetic_mean_m':float(windows[n]['logsum'][i,j]-math.log(windows[n]['count'])),
                      'tail_mean_log_m':float(windows[n]['sumlog'][i,j]/windows[n]['count']),
                      'scope':'perfect boundary finite depth, not asymptotic survival'})
    write_csv('perfect_boundary_scan.csv',rows)
    # Deliberately numerical detection bands, not fitted critical thresholds.
    bands=[]
    for n in CHECKS:
        for i,bi in enumerate(BRANCHES):
            sub=[r for r in rows if r['depth']==n and r['b']==bi]
            entry={'b':int(bi),'depth':n,'grid_spacing':.01}
            for eps in (1e-6,1e-12):
                good=[r['c'] for r in sub if r['log_mean_m']>=math.log(eps)]
                badabove=[r['c'] for r in sub if good and r['c']>=min(good) and r['log_mean_m']<math.log(eps)]
                name='1e6' if eps==1e-6 else '1e12'
                entry['first_c_m_ge_'+name]=min(good) if good else ''
                entry['noncontiguous_'+name]=bool(badabove)
                windowgood=[r['c'] for r in sub if r['tail_log_arithmetic_mean_m']>=math.log(eps)]
                entry['first_c_tailmean_ge_'+name]=min(windowgood) if windowgood else ''
            bands.append(entry)
    write_csv('finite_depth_detection_bands.csv',bands)
    return rows,bands

def mp_axis_audit():
    rows=[]
    with mp.workdps(80):
        for b in FOCUS:
            q=mp.mpf(1);tails={}; sums={}
            vals=[]
            for n in range(CHECKS[-1]):
                if n>=4096:
                    la=mp.log(b)+(b-1)*mp.log1p(-q/2)
                    der=b*(1-q/2)**(b-1)*(2*((1-q)/(1-q/2))**(b-1)-1)
                    vals.append((n,la,mp.log(abs(der)),q))
                a=(1-q/2)**b
                q=-2*a*mp.expm1(b*mp.log1p(-q/(2-q))) if q<1 else mp.mpf(2)**(1-b)
            for N in CHECKS:
                selected=[v for v in vals if N//2<=v[0]<N]
                L=sum(v[1] for v in selected)/len(selected)
                ly=sum(v[2] for v in selected)/len(selected)
                tail=[v[3] for v in selected[-1024:]]
                period=0
                for p in range(1,257):
                    if max(abs(tail[j]-tail[j-p]) for j in range(p,len(tail)))<mp.mpf('1e-50'):
                        period=p;break
                rows.append({'b':b,'depth':N,'precision_dps':80,
                  'c_lin_sampled':mp.nstr(mp.exp(-L),35),'axis_lyapunov_estimate':mp.nstr(ly,35),
                  'period_candidate_tol_1e50':period,
                  'q_min':mp.nstr(min(v[3] for v in selected),35),
                  'q_max':mp.nstr(max(v[3] for v in selected),35),
                  'scope':'80-digit finite-orbit check; chaotic trajectory need not match float pointwise'})
    write_csv('axis_high_precision.csv',rows)
    return rows

def basin_audit(axisrows,history,bands):
    last={r['b']:r for r in axisrows if r['depth']==32768}
    cases=[]
    for b in FOCUS:
        cl=last[b]['c_lin_sampled']
        cset={round(min(.999999,max(.000001,cl+dc)),7) for dc in (-.02,-.005,0,.005,.02)}
        for c in sorted(cset):
            for initial in ('perfect','axis_seed_phase0','axis_seed_phase1'):
                qi=1. if initial=='perfect' else float(history[-1-(initial.endswith('1')),list(BRANCHES).index(b)])
                li=0. if initial=='perfect' else -20.
                # seed must obey m<=q even on a very small-q phase.
                if initial!='perfect':li=min(li,math.log(qi)-2)
                cases.append({'b':b,'c':c,'initial':initial,'q_initial':qi,'log_m_initial':li})
    q=np.array([r['q_initial'] for r in cases]);lm=np.array([r['log_m_initial'] for r in cases])
    c=np.array([r['c'] for r in cases]);b=np.array([r['b'] for r in cases])
    rows=[];old=None
    for n in range(1,32769):
        q,lm,_=logmean_step(q,lm,c,b)
        if n==16384: old=lm.copy()
        if n in CHECKS:
            for i,r in enumerate(cases):
                rows.append({**r,'depth':n,'q':float(q[i]),'log_m':float(lm[i]),
                  'm':float(np.exp(lm[i])),
                  'slope_last_half':float((lm[i]-old[i])/16384) if n==32768 else '',
                  'scope':'multistart finite-depth basin probe; not hysteresis proof'})
    write_csv('multistart_basin_probe.csv',rows)
    return rows

def main():
    start=time.time();val=validate();print('kernel validation',val,flush=True)
    ar,hist=axis_audit();print('axis complete',flush=True)
    sr,bands=survival_audit();print('perfect-boundary coarse scan complete',flush=True)
    basin=basin_audit(ar,hist,bands);print('multistart complete',flush=True)
    mpar=mp_axis_audit();print('high precision axis complete',flush=True)
    summary={'scope':'Exploratory finite-depth diagnostics, no certified phase diagram',
      'branches':BRANCHES.tolist(),'depths':CHECKS,'focus_high_precision':FOCUS,
      'python':sys.version,'numpy':np.__version__,'mpmath':mp.__version__,
      'runtime_seconds':time.time()-start,
      'source_sha256':hashlib.sha256((ROOT/'src/stochastic_tree.py').read_bytes()).hexdigest(),
      'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'axis_sample_definition':'q_0=1; mean over j=N/2,...,N-1; c_lin=exp(-mean log[b(1-q_j/2)^(b-1)]).',
      'finite_depth_detection':'first coarse grid c with m_N >= detection tolerance; not a phase threshold',
      'kernel_validation':val}
    (OUT/'audit_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
