"""Build two manuscript figures using maintained moment kernels and proved bounds.

The trajectories are numerical evaluations of an exact moment recursion, not
exact-arithmetic certificates. All phase-boundary and endpoint-bound claims
refer to independently checked source certificates. No new tail simulation.
"""
from __future__ import annotations

import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import mpmath as mp
import numpy as np
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.stochastic_tree import moment_step_stable

OUT = ROOT / 'results' / 'figures'
ENDPOINT = ROOT / 'results/round8_quality_theory/finite_depth_endpoint_certificate.json'
BOUNDARIES = ROOT / 'results/round8_quality_theory/quality_boundaries.csv'
CSTAR = Fraction(49, 75)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


PREAMBLE = r'''\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{amsmath}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\definecolor{blue}{HTML}{0072B2}
\definecolor{red}{HTML}{D55E00}
\definecolor{ink}{HTML}{263238}
\definecolor{muted}{HTML}{697780}
\begin{document}
\begin{tikzpicture}[font=\fontsize{9}{10}\selectfont,text=ink]
\path[use as bounding box] (0,0) rectangle (180mm,79mm);
\pgfplotsset{base/.style={
 scale only axis,width=66mm,height=48mm,
 tick label style={font=\fontsize{8}{9}\selectfont,text=ink},
 label style={font=\fontsize{9}{10}\selectfont,text=ink},
 axis line style={black!55,line width=.45pt},
 tick style={black!55,line width=.4pt},tick align=outside,
 axis x line*=bottom,axis y line*=left,
 ymajorgrids=true,grid style={black!8,line width=.3pt},
 scaled ticks=false,legend style={draw=none,fill=white,
 font=\fontsize{8}{9}\selectfont,cells={anchor=west}},
 every axis plot/.append style={line width=.9pt},clip=true}}
\node[anchor=west,font=\bfseries\fontsize{10}{11}\selectfont] at (3mm,73mm) {a};
\node[anchor=west,font=\bfseries\fontsize{10}{11}\selectfont] at (94mm,73mm) {b};
'''
ENDING = '\\end{tikzpicture}\n\\end{document}\n'

GLOBAL_TEX = PREAMBLE + r'''
\node[anchor=west,font=\fontsize{9}{10}\selectfont] at (15mm,73mm) {Three-branch onset};
\node[anchor=west,font=\fontsize{9}{10}\selectfont] at (106mm,73mm) {Certified branch separation};
\begin{axis}[base,at={(16mm,17mm)},anchor=south west,
 xmin=.60,xmax=.80,ymin=0,ymax=.76,
 xtick={.60,.65,.70,.75,.80},
 xticklabel style={/pgf/number format/fixed,/pgf/number format/precision=2,
 /pgf/number format/fixed zerofill},
 ytick={0,.2,.4,.6},yticklabels={0,0.2,0.4,0.6},
 xlabel={Edge concurrence $c$},ylabel={Mean concurrence $m_n$},
 legend style={at={(.03,.97)},anchor=north west}]
\addplot[muted,dotted,line width=.85pt]
 table[col sep=comma,x=c,y=m64]{quantum_global_results_b3.csv};
\addlegendentry{$n=64$}
\addplot[blue!55!white,dashed]
 table[col sep=comma,x=c,y=m256]{quantum_global_results_b3.csv};
\addlegendentry{$n=256$}
\addplot[blue]
 table[col sep=comma,x=c,y=m4096]{quantum_global_results_b3.csv};
\addlegendentry{$n=4096$}
\addplot[red,densely dashed,line width=.65pt,forget plot]
 coordinates {(0.653333333333333333,0) (0.653333333333333333,.76)};
\node[anchor=south west,text=red,font=\fontsize{8}{9}\selectfont]
 at (axis cs:.656,.021) {$c_*=49/75$};
\end{axis}
\begin{axis}[base,at={(108mm,17mm)},anchor=south west,
 xmin=.5395,xmax=.5555,ymin=0,ymax=.27,
 xtick={.540,.545,.550,.555},
 xticklabel style={/pgf/number format/fixed,/pgf/number format/precision=3,
 /pgf/number format/fixed zerofill},
 ytick={0,.05,.10,.15,.20,.25},yticklabels={0,0.05,0.10,0.15,0.20,0.25},
 xlabel={Edge concurrence $c$},ylabel={Mean concurrence $m_n$},
 legend style={at={(.02,.98)},anchor=north west}]
\addplot[fill=black!4,draw=none,forget plot]
 coordinates {(.54,0) (.555,0) (.555,.27) (.54,.27)} \closedcycle;
\addplot[fill=red!12,draw=none,forget plot]
 table[col sep=comma,x=c,y=m]{quantum_global_results_b6_parity_polygon.csv} \closedcycle;
\addplot[blue,line width=1.1pt]
 table[col sep=comma,x=c,y=b5_even]{quantum_global_results_b56.csv};
\addlegendentry{$b=5$, $n=4096$}
\addplot[red,dashed]
 table[col sep=comma,x=c,y=b6_odd]{quantum_global_results_b56.csv};
\addlegendentry{$b=6$, $n=4095$}
\addplot[red]
 table[col sep=comma,x=c,y=b6_even]{quantum_global_results_b56.csv};
\addlegendentry{$b=6$, $n=4096$}
\end{axis}
\node[anchor=west,text=muted,font=\fontsize{8}{9}\selectfont]
 at (16mm,5mm) {Perfect boundary; finite-depth trajectories};
\node[anchor=west,text=muted,font=\fontsize{8}{9}\selectfont]
 at (108mm,5mm) {Shading: even--odd finite-depth envelope};
''' + ENDING

QUALITY_TEX = PREAMBLE + r'''
\node[anchor=west,font=\fontsize{9}{10}\selectfont] at (15mm,73mm) {Exact quality-dependent boundary};
\node[anchor=west,font=\fontsize{9}{10}\selectfont] at (106mm,73mm) {Certified endpoint bounds};
\begin{axis}[base,at={(16mm,17mm)},anchor=south west,
 xmode=log,x dir=reverse,xmin=.00001,xmax=.1,ymin=.63,ymax=1.0,
 xtick={.1,.01,.001,.0001,.00001},
 xticklabels={$10^{-1}$,$10^{-2}$,$10^{-3}$,$10^{-4}$,$10^{-5}$},
 ytick={.65,.70,.80,.90,1.0},yticklabels={0.65,0.70,0.80,0.90,1.00},
 xlabel={Target infidelity $1-F_{\min}$},ylabel={Critical edge concurrence $c$},
 legend style={at={(.02,.98)},anchor=north west}]
\addplot[black!40,dotted,line width=.6pt,forget plot]
 coordinates {(.1,.653333333333333333) (.00001,.653333333333333333)};
\addplot[blue]
 table[col sep=comma,x=infidelity,y=bulk]{quantum_quality_boundaries_curves.csv};
\addlegendentry{Bulk, $b=3$}
\addplot[red,dashed]
 table[col sep=comma,x=infidelity,y=root4]{quantum_quality_boundaries_curves.csv};
\addlegendentry{Root, $r=4$}
\node[anchor=south east,text=muted,font=\fontsize{8}{9}\selectfont]
 at (axis cs:.000013,.658) {$49/75$};
\end{axis}
\begin{axis}[base,at={(108mm,17mm)},anchor=south west,
 xmin=.8,xmax=5.2,ymode=log,ymin=1e-39,ymax=2,
 xtick={1,2,3,4,5},ytick={1,1e-10,1e-20,1e-30},
 yticklabels={$1$,$10^{-10}$,$10^{-20}$,$10^{-30}$},
 xlabel={Certified top layers $L$},ylabel={Endpoint probability upper bound},
 legend style={at={(.02,.04)},anchor=south west}]
\addplot[blue,mark=*,mark size=1.6pt]
 table[col sep=comma,x=L,y=bulk]{quantum_quality_boundaries_endpoint.csv};
\addlegendentry{Bulk: $h=62/63$}
\addplot[red,dashed,mark=square*,mark size=1.6pt]
 table[col sep=comma,x=L,y=root4]{quantum_quality_boundaries_endpoint.csv};
\addlegendentry{Root: $h=312/313$}
\node[anchor=north east,text=muted,font=\fontsize{8}{9}\selectfont]
 at (rel axis cs:.98,.98) {$c=21/31$};
\end{axis}
\node[anchor=west,text=muted,font=\fontsize{8}{9}\selectfont]
 at (16mm,5mm) {$h=2F_{\min}-1$; equality excluded};
\node[anchor=west,text=muted,font=\fontsize{8}{9}\selectfont]
 at (108mm,5mm) {Bounds apply for every total depth $n\geq N(L)$};
''' + ENDING

GLOBAL_CAPTION = r'''Global mean-quality onset and certified branch separation.
(a) Mean concurrence m_n=E[C_n 1_{present}] for the three-branch protocol,
starting at the perfect boundary (q_0,m_0)=(1,1). Curves evaluate the exact closed
moment recursion in float64 at the indicated finite depths. The vertical line
marks the proved boundary c_*=49/75: m_n tends to zero for c<=c_* for every
physical initial condition, whereas the perfect-boundary mean stays uniformly
positive for c>c_*. A separate near-critical bound establishes continuous mean
onset. Neither these curves nor the onset bound determine an exact critical
exponent or prove convergence to a positive fixed point. Finite-depth m_n is
positive at c=c_*; the plotted values there are not replaced by their limit.
(b) Five- and six-branch perfect-boundary trajectories in the rigorously
separated interval 0.540<=c<=0.555. Throughout this interval the five-branch
mean vanishes asymptotically and the six-branch mean remains positive. The
six-branch curves show two consecutive depths; the orange fill is their
finite-depth even--odd envelope, not an uncertainty band or a claim of
period-two convergence. Five-branch odd and even values are both retained in
the source data; only the even curve is drawn because both lie below the
display resolution. The gray background identifies the certified separation
interval. Branches use independent, disjoint subtrees; whole-tree resource
budgets differ between b=5 and b=6. All panels use the same specified
available-input, all-success-or-abort protocol without retries. No difference
is attributed uniquely to averaging, and no original-paper microprotocol is
assumed to be uniquely defined by this model.
'''

QUALITY_CAPTION = r'''Exact quality boundaries and finite-depth endpoint bounds.
(a) The least edge concurrence above which the probability of a present output
with fidelity F>=F_min has positive liminf as depth grows, for the b=3 bulk
recursion and a fixed r=4 root fed by independent b=3 subtrees. Write
h=2 F_min-1. The boundaries are max{49/75,tanh(atanh(h)/3)/h} for the bulk and
max{49/75,(1+3t^2)/(3+t^2)} for the root, with t=tanh(atanh(h)/4).
The inequality in c is strict: at the boundary the tail probability tends to
zero. The displayed range has 0<h<1. The horizontal level 49/75 is the global
mean boundary; the rising portions are the support constraints. Formula
values are evaluated at 80 decimal digits. The reversed logarithmic
infidelity axis makes increasing quality requirements run from left to right.
(b) Certified upper bounds at c=21/31 and the limiting support endpoints
h_bulk=62/63 and h_root=312/313. A marker is a rigorous upper bound, not an
estimated or measured probability. The bounds hold for every total depth
n>=N(L). For L=1,...,5, bulk N=(1,2,3,4,6), root N=(1,2,3,5,6); total root
depth includes its r=4 layer. The exact bounds are s_3^((3^L-1)/2) for bulk
and s_4*s_3^(2*(3^(L-1)-1)) for root, where s_3=571/961 and
s_4=457601/923521. Lines only guide the eye between discrete certificates.
Both panels retain the full observable herald record when assigning output
quality. Positive asymptotic tail probability need not imply a useful finite
service rate or an appreciable probability at an experimental resource budget.
'''


def trajectories(c, b, depths):
    q = np.ones_like(c)
    m = np.ones_like(c)
    saved = {}
    for n in range(1, max(depths) + 1):
        q, m = moment_step_stable(q, m, c, b)
        assert np.all(np.isfinite(q)) and np.all(np.isfinite(m))
        assert np.all(q >= -1e-14) and np.all(q <= 1 + 1e-14)
        assert np.all(m >= 0) and np.all(m <= q + 1e-14)
        if n in depths:
            saved[n] = (q.copy(), m.copy())
    return saved


def generate_data():
    c3 = np.unique(np.r_[np.linspace(.60, .80, 241), float(CSTAR)])
    d3 = trajectories(c3, 3, (64, 256, 4096))
    rows = []
    for i, c in enumerate(c3):
        row = {'c': format(c, '.17g')}
        for n, (q, m) in d3.items():
            row[f'q{n}'], row[f'm{n}'] = format(q[i], '.17g'), format(m[i], '.17g')
        rows.append(row)
    write_csv(OUT / 'quantum_global_results_b3.csv', rows)
    c56 = np.linspace(.54, .555, 61)
    d56 = {b: trajectories(c56, b, (4095, 4096)) for b in (5, 6)}
    rows = []
    for i, c in enumerate(c56):
        row = {'c': format(c, '.17g')}
        for b in (5, 6):
            for parity, n in [('odd', 4095), ('even', 4096)]:
                q, m = d56[b][n]
                row[f'b{b}_{parity}'] = format(m[i], '.17g')
                row[f'b{b}_q_{parity}'] = format(q[i], '.17g')
        rows.append(row)
    write_csv(OUT / 'quantum_global_results_b56.csv', rows)
    polygons = [{'c': row['c'], 'm': row['b6_odd']} for row in rows]
    polygons += [{'c': row['c'], 'm': row['b6_even']} for row in rows[::-1]]
    write_csv(OUT / 'quantum_global_results_b6_parity_polygon.csv', polygons)

    mp.mp.dps = 80
    cs = mp.mpf(49) / 75
    def boundary(h):
        t = mp.tanh(mp.atanh(h) / 4)
        return max(cs, mp.tanh(mp.atanh(h)/3)/h), max(cs, (1+3*t*t)/(3+t*t))
    rows = []
    for i in range(241):
        e = mp.power(10, -1-mp.mpf(i)/60)
        h = 1 - 2*e
        bulk, root4 = boundary(h)
        rows.append(dict(infidelity=mp.nstr(e, 40), h=mp.nstr(h, 40),
                         bulk=mp.nstr(bulk, 40), root4=mp.nstr(root4, 40)))
    write_csv(OUT / 'quantum_quality_boundaries_curves.csv', rows)
    # Validate all independently certified rational threshold enclosures.
    checked = 0
    with BOUNDARIES.open(encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            f = Fraction(row['h_exact'])
            vals = boundary(mp.mpf(f.numerator)/f.denominator)
            for key, value in zip(('bulk', 'root4'), vals):
                lo, hi = (Fraction(row[f'{key}_threshold_{side}_exact']) for side in ('lower','upper'))
                lom, him = mp.mpf(lo.numerator)/lo.denominator, mp.mpf(hi.numerator)/hi.denominator
                assert lom <= value <= him, (key, row, value)
                checked += 1
    endpoint = json.loads(ENDPOINT.read_text(encoding='utf-8'))
    lookup = {(row['geometry'], row['top_layers_L']): row for row in endpoint['rows']}
    rows = []
    for layer in range(1, 6):
        row = {'L': layer}
        for geometry in ('bulk', 'root4'):
            record = lookup[geometry, layer]
            bound = Fraction(record['tail_probability_upper'])
            row[geometry] = mp.nstr(mp.mpf(bound.numerator)/bound.denominator, 40)
            row[f'{geometry}_exact'] = str(bound)
            row[f'{geometry}_N'] = record['certified_total_depth_N']
        rows.append(row)
    write_csv(OUT / 'quantum_quality_boundaries_endpoint.csv', rows)
    # Independent high-precision checkpoints, with tolerance for float64 drift.
    hp_errors = []
    for b, c in [(3, mp.mpf(49)/75), (5, mp.mpf(11)/20), (6, mp.mpf(11)/20)]:
        q, m = mp.mpf(1), mp.mpf(1)
        for _ in range(4096):
            q, m = moment_step_stable(q, m, c, b)
        if b == 3:
            i = int(np.argmin(abs(c3-float(c))))
            fq, fm = d3[4096][0][i], d3[4096][1][i]
        else:
            i = int(np.argmin(abs(c56-float(c))))
            fq, fm = d56[b][4096][0][i], d56[b][4096][1][i]
        error = max(abs(q-mp.mpf(float(fq))), abs(m-mp.mpf(float(fm))))
        assert error < mp.mpf('2e-11')
        hp_errors.append(dict(b=b, c=mp.nstr(c,40), depth=4096,
                             max_absolute_error=mp.nstr(error, 12)))
    return dict(boundary_enclosures_checked=checked, high_precision_spotchecks=hp_errors,
                trajectories_float64=True, quality_curves_decimal_precision=80,
                data_points={'b3': len(c3), 'b56_per_b':len(c56), 'quality_boundary':241,
                             'endpoint_certificates':len(endpoint['rows'])})


def compile_and_check(stem, tex, caption, source_paths, audit, extra):
    (OUT/f'{stem}.tex').write_text(tex, encoding='utf-8')
    (OUT/f'{stem}_caption.txt').write_text(caption, encoding='utf-8')
    tools = {name:shutil.which(name) for name in ('pdflatex','pdfinfo','pdffonts','pdfimages','pdftoppm')}
    assert all(tools.values()), tools
    result = subprocess.run([tools['pdflatex'],'-interaction=nonstopmode','-halt-on-error',f'{stem}.tex'],
                            cwd=OUT, text=True, capture_output=True)
    (OUT/f'{stem}_build_stdout.txt').write_text(result.stdout+result.stderr, encoding='utf-8')
    if result.returncode:
        raise RuntimeError(result.stdout[-5000:]+result.stderr)
    checks = {}
    for name, args in [('pdfinfo',[]),('pdffonts',[]),('pdfimages',['-list'])]:
        result = subprocess.run([tools[name],*args,f'{stem}.pdf'],cwd=OUT,text=True,capture_output=True,check=True)
        checks[name] = result.stdout
    images = [line for line in checks['pdfimages'].splitlines() if line.strip() and line.lstrip()[0].isdigit()]
    fonts = [line.split() for line in checks['pdffonts'].splitlines()[2:] if line.strip()]
    assert not images
    assert fonts and all(row[-5]=='yes' for row in fonts)
    assert 'Type 3' not in checks['pdffonts']
    page = PdfReader(OUT/f'{stem}.pdf').pages[0]
    width = float(page.mediabox.width)*25.4/72
    height = float(page.mediabox.height)*25.4/72
    assert abs(width-180)<.02, (width,height)
    subprocess.run([tools['pdftoppm'],'-r','600','-png','-singlefile',f'{stem}.pdf',f'{stem}_600dpi'],
                   cwd=OUT,capture_output=True,check=True)
    (OUT/f'{stem}_checks.txt').write_text('\n\n'.join(k+'\n'+v for k,v in checks.items()),encoding='utf-8')
    manifest = dict(figure_width_mm=width, figure_height_mm=height, vector_pdf=True,
                    embedded_fonts=True,type3_fonts=False,raster_images_in_pdf=0,preview_dpi=600,
                    palette=['#0072B2','#D55E00','#697780'],
                    typography_pt={'ticks':8,'axis_labels':9,'titles':9,'panel_labels':10},
                    source_files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in [Path(__file__), *source_paths]},verification=audit,**extra)
    manifest['outputs'] = sorted(p.name for p in OUT.glob(stem+'*') if p.suffix in ('.pdf','.png','.tex','.csv','.txt'))
    (OUT/f'{stem}_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return dict(stem=stem,width_mm=width,height_mm=height,pdf_bytes=(OUT/f'{stem}.pdf').stat().st_size,
                fonts=len(fonts),raster_images=0)


def main():
    OUT.mkdir(exist_ok=True)
    audit = generate_data()
    paths = [ROOT/'src/stochastic_tree.py',ROOT/'results/round3_theory/critical_global_certificate.json',
             ROOT/'results/round4_positive/continuous_onset_certificate.json',
             ROOT/'results/round4_positive/persistence_certificate.json',
             ROOT/'results/round5_b56_bounds/persistence_certificate.json',
             ROOT/'results/round5_b56_bounds/extinction_b5_certificate.json']
    # Source names are asserted rather than silently replaced by guessed evidence.
    assert all(p.exists() for p in paths), paths
    a = compile_and_check('quantum_global_results',GLOBAL_TEX,GLOBAL_CAPTION,paths,audit,
                         dict(moment_depths_b3=[64,256,4096],moment_depths_b56=[4095,4096],
                              finite_trajectory_not_attractor_certificate=True,
                              exact_critical_exponent_claimed=False,tail_probabilities_inferred=False))
    b = compile_and_check('quantum_quality_boundaries',QUALITY_TEX,QUALITY_CAPTION,[ENDPOINT,BOUNDARIES],audit,
                         dict(boundary_is_strict=True,endpoint_points_are_upper_bounds=True,
                              upper_bound_not_actual_probability=True,
                              root_depth_includes_root_layer=True))
    print(json.dumps(dict(figures=[a,b],verification=audit),indent=2))


if __name__ == '__main__':
    main()
