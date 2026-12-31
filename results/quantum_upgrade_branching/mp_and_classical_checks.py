"""Selected precision checks and information-rich classical references."""
import csv,json,math,sys,time
from pathlib import Path
import numpy as np
import mpmath as mp
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import audit_branching as a

def main():
    start=time.time();rows=[]
    settings={3:(.64,.66),6:(.52,.54),10:(.466,.486),20:(.416,.436),
              25:(.44,.46),30:(.423,.443),40:(.474,.495),100:(.49,.52)}
    with mp.workdps(80):
        for b,cs in settings.items():
            for cf in cs:
                c=mp.mpf(str(cf));q=mp.mpf(1);lm=mp.mpf(0)
                qf=np.array(1.);lf=np.array(0.);logs=[];logsf=[]
                depth=8192
                for n in range(1,depth+1):
                    if lm < -300:
                        L=lm+mp.log(c*b)+(b-1)*mp.log1p(-q/2)
                        Q=2*((1-q/2)**b-(1-q)**b)
                    else:
                        m=mp.exp(lm);s=c*m;ap=1-(q-s)/2;p=ap**b
                        lr=b*mp.log1p(-s/ap)
                        le=mp.ninf if q==1 else b*mp.log1p(-(q+s)/(2*ap))
                        M=-p*mp.expm1(lr)
                        Q=p*(-2*mp.expm1(le)+mp.expm1(lr))
                        L=mp.log(M)
                    q,lm=Q,L
                    qf,lf,_=a.logmean_step(qf,lf,np.array(cf),np.array(b))
                    if n>depth-2048:logs.append(lm);logsf.append(float(lf))
                rows.append({'b':b,'c':cf,'depth':depth,'precision_dps':80,
                    'mp_terminal_log_m':mp.nstr(lm,35),
                    'mp_tail_min_log_m':mp.nstr(min(logs),35),
                    'mp_tail_max_log_m':mp.nstr(max(logs),35),
                    'mp_tail_log_mean_m':mp.nstr(mp.log(sum(mp.exp(x) for x in logs)/len(logs)),35),
                    'float_terminal_log_m':float(lf),
                    'float_tail_log_mean_m':float(np.logaddexp.reduce(np.array(logsf))-math.log(len(logsf))),
                    'scope':'Selected finite-depth check; chaotic orbits not expected to match pointwise'})
                print('mp full',b,cf,mp.nstr(lm,10),flush=True)
    a.write_csv('full_map_high_precision.csv',rows)
    extra=[]
    with mp.workdps(80):
        for b in (13,22,39):
            q=mp.mpf(1);tail=[]
            for n in range(32768):
                q=mp.mpf(2)**(1-b) if q==1 else -2*(1-q/2)**b*mp.expm1(b*mp.log1p(-q/(2-q)))
                if n>=31744:tail.append(q)
            period=0
            for p in range(1,257):
                if max(abs(tail[j]-tail[j-p]) for j in range(p,len(tail)))<mp.mpf('1e-50'):
                    period=p;break
            extra.append({'b':b,'depth':32768,'precision_dps':80,'period_candidate_tol_1e50':period,
                          'q_min':mp.nstr(min(tail),35),'q_max':mp.nstr(max(tail),35)})
    a.write_csv('period_window_high_precision.csv',extra)
    # Fair symmetric tie breaking; for odd b this is ordinary recursive majority.
    reference=[]
    for b in a.BRANCHES:
        b=int(b); d=2*sum((2*k-b)*math.comb(b,k) for k in range(b//2+1,b+1))/2**b
        # Derivative of E[majority] w.r.t incoming bias at zero = d.
        reference.append({'b':b,'c_KS_full_leaf_classical':1/math.sqrt(b),
                          'c_recursive_majority_fair_tie':1/d,
                          'majority_zero_bias_derivative':d,
                          'scope':'Classical reconstruction information benchmark; not a quantum LOCC optimum'})
    a.write_csv('classical_information_references.csv',reference)
    (HERE/'selected_checks_summary.json').write_text(json.dumps({'runtime_seconds':time.time()-start,
      'full_map_cases':len(rows),'extra_period_checks':extra,
      'classical_reference_definition':'Binary symmetric broadcast, c=1-2 epsilon; full leaves for KS; one-bit fair-tie local majority otherwise.'},indent=2),encoding='utf-8')

if __name__=='__main__':main()
