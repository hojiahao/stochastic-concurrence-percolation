"""Follow up the finite-depth basin discrepancy; no invariant-set certificate."""
import csv,math,time
from pathlib import Path
import mpmath as mp
HERE=Path(__file__).resolve().parent
CASES=((39,'0.47','perfect'),(40,'0.4798222','perfect'),(40,'0.4798222','axis_seed'))
rows=[];start=time.time()
with mp.workdps(80):
 for b,cs,initial in CASES:
  c=mp.mpf(cs);q=mp.mpf(1) if initial=='perfect' else mp.mpf('0.030658901812472356')
  lm=mp.mpf(0) if initial=='perfect' else mp.mpf(-20)
  logwindow=[];prev=None
  for n in range(1,65537):
   if lm < -300:
    L=lm+mp.log(c*b)+(b-1)*mp.log1p(-q/2)
    Q=2*((1-q/2)**b-(1-q)**b)
   else:
    m=mp.exp(lm);s=c*m;ap=1-(q-s)/2;p=ap**b
    lr=b*mp.log1p(-s/ap)
    le=mp.ninf if q==1 else b*mp.log1p(-(q+s)/(2*ap))
    M=-p*mp.expm1(lr);Q=p*(-2*mp.expm1(le)+mp.expm1(lr));L=mp.log(M)
   q,lm=Q,L
   if n>8192-2048 and n<=8192 or n>32768-2048 and n<=32768 or n>65536-2048:
    logwindow.append(lm)
   if n in (8192,32768,65536):
    rows.append({'b':b,'c':cs,'initial':initial,'depth':n,'precision_dps':80,
      'q':mp.nstr(q,35),'log_m':mp.nstr(lm,35),'m':mp.nstr(mp.exp(lm),35),
      'tail_min_log_m':mp.nstr(min(logwindow),35),'tail_max_log_m':mp.nstr(max(logwindow),35),
      'tail_log_mean_m':mp.nstr(mp.log(sum(mp.exp(x) for x in logwindow)/len(logwindow)),35),
      'scope':'Finite-depth multistart only; not certified coexistence or phase threshold'})
    logwindow=[]
    print('focused',b,cs,initial,n,mp.nstr(lm,14),flush=True)
with (HERE/'focused_basin_high_precision.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('runtime_seconds',time.time()-start)
