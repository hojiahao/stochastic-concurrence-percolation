"""Render completed round-8 population results; never run a simulation.

Intervals are approximate between-run t intervals. They do not bound particle
population bias. Empty empirical tails are displayed off the probability axis.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess

from pypdf import PdfReader
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results' / 'round8_quality_convergence' / 'main'
OUT = ROOT / 'results' / 'figures'
STEM = 'round8_quality_convergence'


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    assert rows
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def choose(rows, **conditions):
    return [r for r in rows if all(str(r[k]) == str(v) for k, v in conditions.items())]


def one(rows, **conditions):
    selected = choose(rows, **conditions)
    assert len(selected) == 1, (conditions, len(selected))
    return selected[0]


def prepare_curve(name, rows, x_function, diagnostics):
    output = []
    for r in rows:
        mean = float(r['mean'])
        zero = r['all_runs_zero'] == 'True'
        assert (mean == 0) == zero
        low = float(r['t95_low']) if r['t95_low'] else None
        high = float(r['t95_high']) if r['t95_high'] else None
        show_interval = not zero and low is not None and 0 < low <= mean <= high
        if not zero and not show_interval:
            diagnostics.append({'curve': name, 'depth': r['depth'],
                                'population': r['population'],
                                'reason': 'positive estimate, interval not wholly positive; omitted on log axis'})
        output.append({**r, 'plot_x': x_function(r),
                       'plot_y': 'nan' if zero else mean,
                       'error_minus': mean-low if show_interval else 0,
                       'error_plus': high-mean if show_interval else 0,
                       'interval_displayed': show_interval,
                       'zero_is_certified': False})
    output.sort(key=lambda r: float(r['plot_x']))
    path = OUT / f'{STEM}_{name}.csv'
    write_csv(path, output)
    return path.name, output


def plot(filename, color, marker='*', style='', legend=None):
    command = (
        r'\addplot[' + color + ',' + style + ',mark=' + marker +
        r',mark size=1.65pt,mark options={solid'+(',fill=white' if marker=='o' else '')+r'},unbounded coords=jump,error bars/.cd,'
        r'y dir=both,y explicit,error bar style={line width=.45pt},'
        r'error mark options={rotate=90,mark size=1.8pt,line width=.45pt}]'
        '\n' + r'table[col sep=comma,x=plot_x,y=plot_y,y error minus=error_minus,'
        r'y error plus=error_plus]{' + filename + '};\n')
    return command + (r'\addlegendentry{' + legend + '}\n' if legend else '')


def depth_diagnostics(raw, summary, population):
    """Depths share a run: differences must retain replicate pairing."""
    cases = [(3,'7/10','9/10',128,512), (3,'7/10','49/50',128,512),
             (6,'11/20','9/10',127,511), (6,'11/20','9/10',128,512),
             (6,'11/20','9/10',512,511)]
    comparisons = []
    for b,c,h,first,last in cases:
        values = {(int(r['replicate']),int(r['depth'])):float(r['estimate']) for r in raw
                  if (r['b'],r['c'],r['population'],r['geometry'],r['metric']) ==
                  (str(b),c,str(population),'bulk','tail_ge_'+h)
                  and int(r['depth']) in (first,last)}
        differences = [values[i,last]-values[i,first] for i in range(8)]
        mean = statistics.mean(differences)
        se = statistics.stdev(differences)/math.sqrt(8)
        half = float(t.ppf(.975,7))*se
        comparisons.append(dict(b=b,c=c,h=h,population=population,first=first,last=last,
                                paired_mean_difference=mean,paired_se=se,
                                t95_low=mean-half,t95_high=mean+half))
    discrepancies = []
    for r in summary:
        if int(r['population']) == population and r['metric'] in ('q','m') and float(r['between_run_se'])>0:
            discrepancies.append({**r,'descriptive_absolute_error_over_se':
                                  abs(float(r['mean_minus_reference']))/float(r['between_run_se'])})
    discrepancies.sort(key=lambda r:r['descriptive_absolute_error_over_se'],reverse=True)
    result = {'scope':'Paired descriptive depth differences across 8 population runs; '
                     'approximate t intervals exclude particle bias and simultaneous error; '
                     'moment discrepancies are descriptive, not independent hypothesis tests',
              'comparisons':comparisons,'largest_moment_discrepancies_at_max_N':discrepancies[:8]}
    (OUT/f'{STEM}_depth_diagnostics.json').write_text(json.dumps(result,indent=2),encoding='utf-8')


TEX = r'''\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{amsmath,amssymb,pgfplots}
\pgfplotsset{compat=1.18}
\definecolor{blue}{HTML}{0072B2}
\definecolor{red}{HTML}{D55E00}
\definecolor{ink}{HTML}{263238}
\definecolor{muted}{HTML}{697780}
\begin{document}
\begin{tikzpicture}[font=\fontsize{8}{9}\selectfont,text=ink]
\path[use as bounding box] (0,0) rectangle (180mm,90mm);
\pgfplotsset{base/.style={scale only axis,width=43mm,height=44mm,
 tick label style={font=\fontsize{7}{8}\selectfont,text=ink},
 label style={font=\fontsize{8}{9}\selectfont,text=ink},
 axis line style={black!55,line width=.45pt},
 tick style={black!55,line width=.4pt},tick align=outside,
 axis x line*=bottom,axis y line*=left,
 ymajorgrids=true,grid style={black!8,line width=.3pt},
 scaled ticks=false,
 legend style={draw=none,fill=none,font=\fontsize{7}{8}\selectfont,
 cells={anchor=west},row sep=0pt},
 every axis plot/.append style={line width=.85pt},clip=false}}
\node[anchor=west,font=\bfseries\fontsize{10}{11}\selectfont] at (2mm,85mm) {a};
\node[anchor=west] at (10mm,85mm) {Quality across depth};
\node[anchor=west,text=muted] at (15mm,78mm) {$b=3$, $c=0.70$; $N=@@NMAX@@$};
\node[anchor=west,font=\bfseries\fontsize{10}{11}\selectfont] at (63mm,85mm) {b};
\node[anchor=west] at (71mm,85mm) {Population check};
\node[anchor=west,text=muted] at (76mm,78mm) {$b=3$, $c=0.70$; $n=@@DEPTH@@$};
\node[anchor=west,font=\bfseries\fontsize{10}{11}\selectfont] at (124mm,85mm) {c};
\node[anchor=west] at (132mm,85mm) {Odd and even depths};
\node[anchor=west,text=muted] at (137mm,78mm) {$c=0.55$, $h=0.90$};
\begin{axis}[base,ymode=log,log basis y=10,at={(15mm,27mm)},anchor=south west,
 xmin=1,xmax=@@DEPTH@@,xmode=log,log basis x=2,
 xtick={1,8,64,512},xticklabels={1,8,64,512},
 ymin=1e-4,ymax=1,ytick={1e-4,1e-3,1e-2,1e-1,1},
 xlabel={Tree depth $n$},ylabel={Tail probability $\widehat H_n(h)$},
 legend pos=north east]
@@PANEL_A@@
\end{axis}
\begin{axis}[base,ymode=log,log basis y=10,at={(76mm,27mm)},anchor=south west,
 xmin=.7,xmax=3.3,xtick={1,2,3},xticklabels={@@NLABELS@@},
 ymin=1e-4,ymax=.2,ytick={1e-4,1e-3,1e-2,1e-1},
 xlabel={Population size $N$}]
@@PANEL_B@@
\end{axis}
\begin{axis}[base,ymode=log,log basis y=10,width=39mm,at={(137mm,27mm)},anchor=south west,
 xmin=100,xmax=540,xtick={128,256,512},xticklabels={127/128,255/256,511/512},
 xticklabel style={font=\fontsize{6.5}{7.5}\selectfont},
 ymin=@@CYMIN@@,ymax=.03,
 xlabel={Adjacent tree depths},legend pos=north west]
@@PANEL_C@@
@@ZERO_STRIP@@
\end{axis}
\node[anchor=west,text=muted,font=\fontsize{7}{8}\selectfont] at (15mm,7mm)
 {Eight independent population runs; intervals do not bound particle bias.};
\end{tikzpicture}
\end{document}
'''


CAPTION = '''Quality-tail estimates and finite-population checks for the declared
available-input/all-success-abort rank-2 Bell protocol. The estimated tail is
P(present and C_n >= h), where C_n is the conditional concurrence given the full
available protocol record; failed outputs do not contribute. All panels show
bulk modules, not the distinct root-degree-b+1 geometry. Starting boundary is
(q_0,m_0)=(1,1); n is tree reduction depth, not physical time.
(a) b=3, c=0.70, h=0.90 (blue) and 0.98 (vermillion), at the largest population.
(b) The same thresholds and colors at the largest reported depth, versus the
three tested population sizes. The runs at different N use independent seeds.
(c) b=5 (blue, outside-axis strip) and b=6 (vermillion), c=0.55, h=0.90, at the largest population.
Filled triangles are odd depths and open circles are even depths; the ticks
identify adjacent depth pairs. The small horizontal offsets separate parity
markers visually and do not introduce additional simulated depths. Empty-tail
markers in the labeled strip outside the probability axis mean that every run
recorded zero tail particles; their vertical location is not a probability,
an upper bound, or evidence of a strictly zero tail. No [0,0] interval is drawn.
Error bars are approximate 95% between-run t intervals from eight independent
repetitions of the entire particle evolution, with resampling from the previous
empirical law. They quantify run variation, not finite-population bias, and
have no simultaneous-coverage guarantee. Intervals crossing zero cannot be
shown on logarithmic axes; any such omission is recorded in the manifest and
the unmodified interval remains in the plotted-source CSV. Particle genealogies
are dependent within a run; N is not a count of independent exact trees.
Connecting segments are guides across the selected depths or sizes. The
finite-depth/size agreement shown here does not prove convergence of the full
quality law, its asymptotic probability, or the endpoint theorem. Raw results,
including high-threshold all-zero observations outside these panels, are kept
in the source summary and runs CSV files.
'''


def main():
    for filename in ('summary.csv', 'runs.csv', 'audit.json', 'population_comparisons.csv'):
        if not (DATA / filename).is_file():
            raise SystemExit(f'Completed main results required: missing {DATA / filename}; no simulation started.')
    audit = json.loads((DATA / 'audit.json').read_text(encoding='utf-8'))
    rows = read_csv(DATA / 'summary.csv')
    sizes = sorted(audit['population_sizes'])
    assert len(sizes) == 3 and audit['replicates'] == 8
    assert audit['maximum_depth'] == 512
    assert len(rows) == audit['summary_rows']
    nmax, depth = max(sizes), audit['maximum_depth']
    OUT.mkdir(exist_ok=True)
    diagnostics, curve_data, panel_a, panel_b, panel_c = [], [], '', '', ''
    for h, color in [('9/10', 'blue'), ('49/50', 'red')]:
        subset = choose(rows, b=3, c='7/10', population=nmax, geometry='bulk', metric='tail_ge_'+h)
        filename, prepared = prepare_curve('a_h'+h.replace('/', '_'), subset,
                                          lambda r: int(r['depth']), diagnostics)
        curve_data += prepared
        panel_a += plot(filename, color, legend='$h='+('0.90' if h=='9/10' else '0.98')+'$')
        subset = choose(rows, b=3, c='7/10', depth=depth, geometry='bulk', metric='tail_ge_'+h)
        filename, prepared = prepare_curve('b_h'+h.replace('/', '_'), subset,
                                          lambda r: sizes.index(int(r['population']))+1, diagnostics)
        curve_data += prepared
        panel_b += plot(filename, color)
    zeros, positive_c = [], []
    for b, color in [(5, 'blue'), (6, 'red')]:
        for parity, marker, style in [(1, 'triangle*', 'solid'), (0, 'o', 'densely dashed')]:
            subset = [r for r in choose(rows, b=b, c='11/20', population=nmax,
                       geometry='bulk', metric='tail_ge_9/10')
                      if int(r['depth']) in (127,128,255,256,511,512)
                      and int(r['depth']) % 2 == parity]
            assert len(subset) == 3
            filename, prepared = prepare_curve(f'c_b{b}_'+('odd' if parity else 'even'), subset,
                lambda r: int(r['depth'])+(1 if parity else 0)+(-5 if parity else 5), diagnostics)
            curve_data += prepared
            # An all-NaN series creates no PGFPlots legend slot. Explicitly
            # generate the two observed b=6 legend entries only; b=5 is labeled
            # in its outside-axis strip rather than mislabeling red curves.
            panel_c += plot(filename, color, marker, style,
                            f'$b={b}$, '+('odd' if parity else 'even') if b == 6 else None)
            for r in prepared:
                if r['all_runs_zero'] == 'True':
                    zeros.append({'row': r, 'color': color, 'marker': marker})
                else:
                    positive_c.append(float(r['mean']))
    assert positive_c
    cymin = min(1e-4, 10**math.floor(math.log10(min(positive_c)))-1e-20)
    zero_strip = ''
    if zeros:
        zero_strip += r'\node[anchor=north west,text=muted,font=\fontsize{6.5}{7.5}\selectfont] at (rel axis cs:0,-.32) {$b=5$: no sampled tail};'+'\n'
        for z in zeros:
            x = (float(z['row']['plot_x'])-100)/440
            symbol = r'$\blacktriangle$' if z['marker'] == 'triangle*' else r'$\circ$'
            zero_strip += r'\node[text='+z['color']+r',font=\fontsize{7}{8}\selectfont] at (rel axis cs:'+str(x)+r',-.43) {'+symbol+'};\n'
    tex = TEX
    replacements = {'NMAX': '2^{'+str(int(math.log2(nmax)))+'}', 'DEPTH': str(depth),
        'NLABELS': ','.join('$2^{'+str(int(math.log2(n)))+'}$' for n in sizes),
        'CYMIN': f'{cymin:.9g}', 'PANEL_A': panel_a, 'PANEL_B': panel_b,
        'PANEL_C': panel_c, 'ZERO_STRIP': zero_strip}
    for key, value in replacements.items():
        tex = tex.replace('@@'+key+'@@', value)
    assert '@@' not in tex
    (OUT / f'{STEM}.tex').write_text(tex, encoding='utf-8')
    (OUT / f'{STEM}_caption.txt').write_text(CAPTION, encoding='utf-8')
    write_csv(OUT / f'{STEM}_selected_source.csv', curve_data)
    tools = {name: shutil.which(name) for name in ('pdflatex','pdfinfo','pdffonts','pdfimages','pdftoppm')}
    assert all(tools.values()), tools
    build = subprocess.run([tools['pdflatex'], '-interaction=nonstopmode', '-halt-on-error',
                            f'{STEM}.tex'], cwd=OUT, text=True, capture_output=True,
                           encoding='utf-8', errors='replace')
    (OUT / f'{STEM}_build_stdout.txt').write_text(build.stdout+build.stderr, encoding='utf-8')
    if build.returncode:
        raise RuntimeError(build.stdout[-5000:]+build.stderr)
    checks = {}
    for name, args in [('pdfinfo',[]),('pdffonts',[]),('pdfimages',['-list'])]:
        checks[name] = subprocess.run([tools[name], *args, f'{STEM}.pdf'], cwd=OUT,
                                     check=True, capture_output=True, text=True,
                                     encoding='utf-8', errors='replace').stdout
    image_rows = [r for r in checks['pdfimages'].splitlines() if r.strip() and r.lstrip()[0].isdigit()]
    font_rows = [r.split() for r in checks['pdffonts'].splitlines()[2:] if r.strip()]
    assert not image_rows
    assert font_rows and all(r[-5]=='yes' for r in font_rows)
    assert 'Type 3' not in checks['pdffonts']
    page = PdfReader(OUT / f'{STEM}.pdf').pages[0]
    width, height = (float(page.mediabox.width)*25.4/72, float(page.mediabox.height)*25.4/72)
    assert abs(width-180)<.02 and abs(height-90)<.02
    subprocess.run([tools['pdftoppm'], '-r', '600', '-png', '-singlefile',
                    f'{STEM}.pdf', f'{STEM}_600dpi'], cwd=OUT, check=True, capture_output=True)
    (OUT / f'{STEM}_checks.txt').write_text('\n\n'.join(k+'\n'+v for k,v in checks.items()), encoding='utf-8')
    source_paths = [DATA/p for p in ('summary.csv','runs.csv','audit.json','population_comparisons.csv')]
    source_paths += [ROOT/'experiments'/'round8_quality_convergence.py', Path(__file__)]
    manifest = {'figure_mm':[width,height], 'vector_only':True, 'all_fonts_embedded':True,
                'type3_fonts':False,'preview_dpi':600,'palette':['#0072B2','#D55E00'],
                'replicates':8,'population_sizes':sizes,'new_simulations':False,
                'zero_rows_off_axis':len(zeros),'interval_omissions':diagnostics,
                'interval_scope':'approximate between-run t; excludes population bias; not simultaneous',
                'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}}
    (OUT / f'{STEM}_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    depth_diagnostics(read_csv(DATA/'runs.csv'),rows,nmax)
    print(json.dumps(manifest,indent=2))


if __name__ == '__main__':
    main()
