"""Build the certified recovery-reversal illustration in PGFPlots.

Numerical trajectories illustrate, rather than establish, the separate exact
certificates. Only the generated PDF is copied into manuscript/figures.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import mpmath as mp
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.stochastic_tree import moment_step_stable
from src.protocol_variants import sequential_moment_step

OUT=ROOT/'results'/'figures'
STEM='quantum_recovery_reversal'
CERT_DIR=ROOT/'results'/'quantum_upgrade_recovery'
CERTIFICATES=(CERT_DIR/'abort_persistence_certificate.json',
              CERT_DIR/'recovery_extinction_certificate.json',
              CERT_DIR/'bounded_review.json',
              ROOT/'results'/'round9_reversal'/'reversal_certificates.json')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

TEX=r'''\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{amsmath,pgfplots}
\pgfplotsset{compat=1.18}
\definecolor{abort}{HTML}{0072B2}
\definecolor{recovery}{HTML}{D55E00}
\definecolor{ink}{HTML}{263238}
\definecolor{muted}{HTML}{697780}
\begin{document}
\begin{tikzpicture}[font=\fontsize{9}{10}\selectfont,text=ink]
\path[use as bounding box] (0,0) rectangle (180mm,88mm);
\pgfplotsset{base/.style={scale only axis,width=65mm,height=50mm,
 tick label style={font=\fontsize{8}{9}\selectfont,text=ink},
 label style={font=\fontsize{9}{10}\selectfont,text=ink},
 axis line style={black!55,line width=.45pt},tick style={black!55,line width=.4pt},
 tick align=outside,axis x line*=bottom,axis y line*=left,ymajorgrids=true,
 grid style={black!8,line width=.3pt},scaled ticks=false,
 legend style={draw=none,fill=white,fill opacity=.9,text opacity=1,
 font=\fontsize{7.5}{8.5}\selectfont,cells={anchor=west},row sep=1pt},
 every axis plot/.append style={line width=.95pt}}}
\node[anchor=west,font=\bfseries\fontsize{10}{11}\selectfont] at (3mm,81mm) {a};
\node[anchor=west] at (13mm,81mm) {Availability feedback};
\node[anchor=west,font=\bfseries\fontsize{10}{11}\selectfont] at (94mm,81mm) {b};
\node[anchor=west] at (104mm,81mm) {Opposite recursive phases};
\begin{axis}[base,at={(16mm,23mm)},anchor=south west,
 xmode=log,log basis x=2,xmin=1,xmax=8193,
 xtick={1,5,33,257,2049,8193},xticklabels={0,4,32,256,2048,8192},
 xlabel={Tree depth $n$},
 ymin=.15,ymax=1.02,ytick={.2,.4,.6,.8,1},
 ylabel={Output probability $q_n$},legend pos=north east]
\addplot[abort,solid] table[col sep=comma,x=plot_x,y=q_abort]{quantum_recovery_reversal_even.csv};
\addlegendentry{Abort: even $n$}
\addplot[abort,densely dashed] table[col sep=comma,x=plot_x,y=q_abort]{quantum_recovery_reversal_odd.csv};
\addlegendentry{Abort: odd $n$}
\addplot[recovery,solid] table[col sep=comma,x=plot_x,y=q_recovery]{quantum_recovery_reversal_plot.csv};
\addlegendentry{Sequential recovery}
\node[anchor=south east,text=muted,font=\fontsize{7.5}{8.5}\selectfont]
 at (rel axis cs:.98,.03) {$b=6$, $c=267/500$};
\end{axis}
\begin{axis}[base,at={(108mm,23mm)},anchor=south west,
 xmode=log,log basis x=2,xmin=1,xmax=8193,
 xtick={1,5,33,257,2049,8193},xticklabels={0,4,32,256,2048,8192},
 xlabel={Tree depth $n$},
 ymode=log,log basis y=10,ymin=1e-10,ymax=1.5,
 ytick={1e-10,1e-8,1e-6,1e-4,1e-2,1},
 ylabel={Mean concurrence $m_n$}]
\addplot[draw=none,fill=abort,fill opacity=.065,forget plot]
 coordinates {(1,.03) (8193,.03) (8193,1.5) (1,1.5)} \closedcycle;
\addplot[abort!65!black,densely dotted,line width=.7pt,forget plot]
 coordinates {(1,.03) (8193,.03)};
\addplot[abort,solid] table[col sep=comma,x=plot_x,y=m_abort]{quantum_recovery_reversal_even.csv};
\addplot[abort,densely dashed] table[col sep=comma,x=plot_x,y=m_abort]{quantum_recovery_reversal_odd.csv};
\addplot[recovery,solid] table[col sep=comma,x=plot_x,y=m_recovery]{quantum_recovery_reversal_plot.csv};
\node[anchor=south east,text=abort!75!black,font=\fontsize{7.5}{8.5}\selectfont]
 at (axis cs:6900,.037) {$m_n^{\rm abort}>3/100$};
\end{axis}
% Linear-scale inset resolves the two positive abort phases without distorting
% the shared logarithmic main axis or adding an artificial vertical offset.
\begin{axis}[scale only axis,at={(120mm,30mm)},anchor=south west,
 width=43mm,height=17mm,xmode=log,log basis x=2,
 xmin=513,xmax=8193,xtick={513,2049,8193},xticklabels={512,2048,8192},
 ymin=.026,ymax=.057,ytick={.03,.04,.05},
 tick label style={font=\fontsize{6.5}{7.5}\selectfont,text=ink},
 yticklabel style={/pgf/number format/fixed,/pgf/number format/precision=2},
 axis line style={black!45,line width=.35pt},
 tick style={black!45,line width=.35pt},tick align=outside,
 axis background/.style={fill=white},
 title={Abort detail},title style={font=\fontsize{7}{8}\selectfont,yshift=-2pt},
 axis x line*=bottom,axis y line*=left,scaled ticks=false,
 every axis plot/.append style={line width=.8pt}]
\addplot[draw=none,fill=abort,fill opacity=.065,forget plot]
 coordinates {(513,.03) (8193,.03) (8193,.057) (513,.057)} \closedcycle;
\addplot[abort!65!black,densely dotted,line width=.6pt]
 coordinates {(513,.03) (8193,.03)};
\addplot[abort,solid]
 table[col sep=comma,x=plot_x,y=m_abort]{quantum_recovery_reversal_inset_even.csv};
\addplot[abort,densely dashed]
 table[col sep=comma,x=plot_x,y=m_abort]{quantum_recovery_reversal_inset_odd.csv};
\end{axis}
\node[anchor=west,text=muted,font=\fontsize{7.5}{8.5}\selectfont]
 at (16mm,7mm) {Logarithmic $n+1$ scale; perfect boundary};
\node[anchor=west,text=muted,font=\fontsize{7.5}{8.5}\selectfont]
 at (108mm,7mm) {Shading: certified abort lower bound};
\end{tikzpicture}
\end{document}
'''

def main():
    start=time.time();OUT.mkdir(exist_ok=True)
    abort_cert=json.loads(CERTIFICATES[0].read_text(encoding='utf-8'))
    recovery_cert=json.loads(CERTIFICATES[1].read_text(encoding='utf-8'))
    review=json.loads(CERTIFICATES[2].read_text(encoding='utf-8'))
    interval_cert=json.loads(CERTIFICATES[3].read_text(encoding='utf-8'))
    assert abort_cert['c']=='267/500' and abort_cert['b']==6
    assert recovery_cert['contraction_factor_after_capture']=='1999/2000'
    assert review['all_passed'] is True
    assert interval_cert['b6_sequential_extinction']['all_c_at_most']=='107/200'
    assert interval_cert['b6_sequential_extinction']['trapping_interval']==['3333/5000','4/5']
    depths=8192;rows=[];max_q_err=max_m_abs=max_m_rel=0.
    qf=mf=rf=sf=1.
    with mp.workdps(80):
        c=mp.mpf(267)/500;q=m=r=s=mp.mpf(1)
        min_abort=mp.mpf(1);capture_index=None;max_recovery_ratio=mp.mpf(0)
        for n in range(depths+1):
            assert 0<m<=q<=1 and 0<s<=r<=1
            assert m>mp.mpf(3)/100
            min_abort=min(min_abort,m)
            if capture_index is None and mp.mpf(333)/500<=r<=mp.mpf(4)/5:
                capture_index=n
            rows.append({'depth':n,'plot_x':n+1,
                         'q_abort':mp.nstr(q,40),'m_abort':mp.nstr(m,40),
                         'q_recovery':mp.nstr(r,40),'m_recovery':mp.nstr(s,40)})
            max_q_err=max(max_q_err,abs(qf-float(q)),abs(rf-float(r)))
            max_m_abs=max(max_m_abs,abs(mf-float(m)),abs(sf-float(s)))
            max_m_rel=max(max_m_rel,abs(mf-float(m))/float(m),abs(sf-float(s))/float(s))
            if n==depths:break
            q,m=moment_step_stable(q,m,c,6)
            r,new_s=sequential_moment_step(r,s,c,6)
            if capture_index is not None:max_recovery_ratio=max(max_recovery_ratio,new_s/s)
            s=new_s
            qf,mf=moment_step_stable(qf,mf,.534,6)
            rf,sf=sequential_moment_step(rf,sf,.534,6)
        final={k:rows[-1][k] for k in rows[-1] if k!='plot_x'}
        min_abort_string=mp.nstr(min_abort,40)
        max_ratio_string=mp.nstr(max_recovery_ratio,40)
        assert max_recovery_ratio<=mp.mpf(1999)/2000
    assert max_q_err<1e-11 and max_m_abs<1e-11 and max_m_rel<1e-9
    write_csv(OUT/f'{STEM}_all_depths.csv',rows)
    # Keep every early depth and both parities around a logarithmic late grid.
    selected=set(range(129))
    for j in range(281):
        n=int(round(2**(7+6*j/280)))
        selected.update((max(0,n-1),n,min(depths,n+1)))
    selected.update((depths-1,depths))
    plot_rows=[r for r in rows if r['depth'] in selected]
    write_csv(OUT/f'{STEM}_plot.csv',plot_rows)
    for parity,label in ((0,'even'),(1,'odd')):
        write_csv(OUT/f'{STEM}_{label}.csv',[r for r in plot_rows if r['depth']%2==parity])
        write_csv(OUT/f'{STEM}_inset_{label}.csv',[r for r in plot_rows if r['depth']%2==parity and r['depth']>=512])
    (OUT/f'{STEM}.tex').write_text(TEX,encoding='utf-8')
    tools={k:shutil.which(k) for k in ('pdflatex','pdfinfo','pdffonts','pdfimages','pdftoppm')}
    assert all(tools.values()),tools
    result=subprocess.run([tools['pdflatex'],'-interaction=nonstopmode','-halt-on-error',f'{STEM}.tex'],
                           cwd=OUT,text=True,encoding='utf-8',errors='replace',capture_output=True)
    (OUT/f'{STEM}_build_stdout.txt').write_text(result.stdout+result.stderr,encoding='utf-8')
    if result.returncode:raise RuntimeError(result.stdout[-5000:]+result.stderr)
    checks={}
    for name,args in (('pdfinfo',[]),('pdffonts',[]),('pdfimages',['-list'])):
        r=subprocess.run([tools[name],*args,f'{STEM}.pdf'],cwd=OUT,text=True,encoding='utf-8',errors='replace',capture_output=True,check=True)
        checks[name]=r.stdout
    fonts=[line.split() for line in checks['pdffonts'].splitlines()[2:] if line.strip()]
    assert fonts and all(row[-5]=='yes' for row in fonts),checks['pdffonts']
    assert 'Type 3' not in checks['pdffonts']
    images=[line for line in checks['pdfimages'].splitlines() if line.strip() and line.lstrip()[0].isdigit()]
    assert not images
    pdf=OUT/f'{STEM}.pdf';page=PdfReader(pdf).pages[0]
    width=float(page.mediabox.width)*25.4/72;height=float(page.mediabox.height)*25.4/72
    assert abs(width-180)<.02 and abs(height-88)<.02,(width,height)
    subprocess.run([tools['pdftoppm'],'-r','600','-png','-singlefile',f'{STEM}.pdf',f'{STEM}_600dpi'],
                   cwd=OUT,check=True,capture_output=True)
    (OUT/f'{STEM}_pdf_checks.txt').write_text('\n\n'.join(k+'\n'+v for k,v in checks.items()),encoding='utf-8')
    destination=ROOT/'manuscript'/'figures'/pdf.name
    shutil.copy2(pdf,destination)
    manifest={'figure':str(pdf.relative_to(ROOT)),'copied_pdf':str(destination.relative_to(ROOT)),
      'branches':6,'edge_c_exact':'267/500','perfect_boundary_q0_m0':[1,1],
      'precision_decimal_digits':80,'all_depths':[0,depths],'total_exact_moment_samples':len(rows),
      'plot_sample_count':len(plot_rows),'plot_sampling':'every depth 0..128, logarithmic later grid plus adjacent odd/even depths',
      'plot_x':'n+1, logarithmic scale; labels show original n',
      'minimum_abort_m_sampled':min_abort_string,'abort_bound_is_separate_exact_certificate':'3/100',
      'recovery_first_sampled_capture_depth':capture_index,
      'maximum_recovery_ratio_after_sampled_capture':max_ratio_string,
      'recovery_contraction_is_separate_exact_certificate':'1999/2000',
      'finite_depth_trajectories_do_not_prove_phase':True,'final_depth_values':final,
      'float_vs_80digit_max_q_abs_error':max_q_err,
      'float_vs_80digit_max_m_abs_error':max_m_abs,
      'float_vs_80digit_max_m_relative_error':max_m_rel,
      'figure_width_mm':width,'figure_height_mm':height,'vector_pdf':True,
      'raster_images_in_pdf':len(images),'fonts_all_embedded':True,'type3_fonts':False,
      'preview_dpi':600,'palette':['#0072B2','#D55E00'],
      'sha256_sources':{str(p.relative_to(ROOT)):sha(p) for p in (*CERTIFICATES,
         ROOT/'src'/'stochastic_tree.py',ROOT/'src'/'protocol_variants.py',Path(__file__))},
      'sha256_pdf':sha(pdf),'copy_hash_matches':sha(pdf)==sha(destination),
      'formal_main_tex_modified':False,'runtime_seconds':time.time()-start}
    (OUT/f'{STEM}_validation.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
