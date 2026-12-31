"""Build a vector-only PGFPlots figure from completed round-7 evidence.

No simulation or new certificate search is performed. The c-dependent bands
evaluate the already certified q intervals; bars copy the recorded local probes.
"""
import csv
from decimal import Decimal, localcontext
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results'/'figures'
STEM = 'round7_mechanism'
CERT = ROOT/'results'/'round7_mechanism'/'mechanism_certificate.json'
PROBES = ROOT/'results'/'round7_cross_background'/'local_probes.csv'


def decimal(x):
    with localcontext() as context:
        context.prec = 40
        return str(Decimal(x.numerator)/Decimal(x.denominator))


def interval(obj):
    return tuple(F(v['exact']) for v in obj)


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


TEX = r'''\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{amsmath}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\definecolor{five}{HTML}{0072B2}
\definecolor{six}{HTML}{D55E00}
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
  scaled ticks=false,legend style={draw=none,fill=none,
    font=\fontsize{8}{9}\selectfont,cells={anchor=west}},
  every axis plot/.append style={line width=.9pt},clip=false}}
\node[anchor=west,font=\bfseries\fontsize{10}{11}\selectfont] at (3mm,73mm) {a};
\node[anchor=west,font=\fontsize{9}{10}\selectfont] at (15mm,73mm) {Local quality response};
\node[anchor=west,font=\bfseries\fontsize{10}{11}\selectfont] at (94mm,73mm) {b};
\node[anchor=west,font=\fontsize{9}{10}\selectfont] at (106mm,73mm) {Matched local rules};
\begin{axis}[base,at={(16mm,17mm)},anchor=south west,
  xmin=.5395,xmax=.5555,ymin=.91,ymax=1.11,
  xtick={.540,.545,.550,.555},
  xticklabel style={/pgf/number format/fixed,/pgf/number format/precision=3,
    /pgf/number format/fixed zerofill},
  ytick={.92,.96,1,1.04,1.08},
  xlabel={Edge concurrence $c$},ylabel={Two-step quality multiplier},
  legend pos=north west]
\addplot[fill=five!22,draw=none,forget plot]
  table[col sep=comma,x=c,y=five]{round7_mechanism_band_polygons.csv} \closedcycle;
\addplot[five,densely dashed]
  table[col sep=comma,x=c,y=five_high]{round7_mechanism_multipliers.csv};
\addlegendentry{$b=5$: fixed background}
\addplot[fill=six!22,draw=none,forget plot]
  table[col sep=comma,x=c,y=six]{round7_mechanism_band_polygons.csv} \closedcycle;
\addplot[six]
  table[col sep=comma,x=c,y=six_high]{round7_mechanism_multipliers.csv};
\addlegendentry{$b=6$: periodic background}
\addplot[black!45,line width=.55pt,forget plot]
  coordinates {(.5395,1) (.5555,1)};
\node[anchor=south east,text=muted,font=\fontsize{8}{9}\selectfont]
  at (axis cs:.5554,1.002) {Unity};
\end{axis}
\begin{axis}[base,at={(108mm,17mm)},anchor=south west,
  xmin=.55,xmax=2.45,ymin=0,ymax=.215,
  xtick={1,2},xticklabels={$b=5$ background,$b=6$ background},
  ytick={0,.05,.10,.15,.20},yticklabels={0,0.05,0.10,0.15,0.20},
  xlabel={Input background at depth 128},
  ylabel={Output mean concurrence $M$},
  legend style={at={(.02,.99)},anchor=north west}]
\addplot[ybar,area legend,bar width=10pt,bar shift=-5.5pt,
  draw=five,line width=.5pt,fill=five!82]
  table[col sep=comma,x=x,y=five]{round7_mechanism_cross_bars.csv};
\addlegendentry{Five inputs}
\addplot[ybar,area legend,bar width=10pt,bar shift=5.5pt,
  draw=six,line width=.5pt,fill=six!82]
  table[col sep=comma,x=x,y=six]{round7_mechanism_cross_bars.csv};
\addlegendentry{Six inputs}
\node[anchor=south,font=\fontsize{8}{9}\selectfont]
  at (axis cs:1,.022) {$\Delta M=-0.00090$};
\node[anchor=south,font=\fontsize{8}{9}\selectfont]
  at (axis cs:2,.177) {$\Delta M=-0.01811$};
\node[anchor=north east,text=muted,font=\fontsize{8}{9}\selectfont]
  at (rel axis cs:.99,.99) {$c=0.55$};
\end{axis}
\node[anchor=west,text=muted,font=\fontsize{8}{9}\selectfont]
  at (16mm,5mm) {Certified zero-quality backgrounds};
\node[anchor=west,text=muted,font=\fontsize{8}{9}\selectfont]
  at (108mm,5mm) {Perfect-boundary trajectories};
\end{tikzpicture}
\end{document}
'''

CAPTION = r'''Availability backgrounds and the effect of an additional input.
(a) Certified two-step quality multipliers near m=0 for the five-branch fixed
background, L_5(q_5;c)^2, and the six-branch period-two background,
L_6(q_A;c)L_6(q_B;c). Bands enclose the multipliers using the certified rational
intervals for q_5, q_A and q_B; their true widths are narrower than, or comparable
to, the plotted strokes and have not been visually enlarged. These are
deterministic certificate enclosures, not statistical confidence intervals.
The unity line separates local contraction from expansion. Panel (a) is a local
statement near the zero-quality axis, not a proof of the global phase boundary.
(b) Output mean concurrence for five- and six-input local rules applied to the
same depth-128 inputs of each actual b=5 or b=6 trajectory, starting from the
perfect boundary (q_0,m_0)=(1,1), at c=0.55. Both local comparisons configure six
labelled slots; the five-input rule precommits to ignoring label six. Delta M
means six-input minus five-input output. The additional input lowers the mean
in both backgrounds, although outputs in the six-branch background are larger.
Backgrounds differ in both existence probability q and mean quality m; the
whole-tree resource budgets are not matched. Panel (b) is a finite-depth
controlled comparison, not a global-attraction or unique-causal-decomposition
claim. All quantities are dimensionless; no deep quality-tail probabilities
are inferred from the two moments.
'''


def main():
    OUT.mkdir(exist_ok=True)
    cert=json.loads(CERT.read_text(encoding='utf-8'))['backgrounds']
    q5=interval(cert['b5']['I'])
    qa,qb=interval(cert['b6']['I']),interval(cert['b6']['J'])
    rows=[]
    for i in range(61):
        c=F(27,50)+F(i,4000)
        low5=(5*c*(1-q5[1]/2)**4)**2
        high5=(5*c*(1-q5[0]/2)**4)**2
        low6=(6*c)**2*((1-qa[1]/2)*(1-qb[1]/2))**5
        high6=(6*c)**2*((1-qa[0]/2)*(1-qb[0]/2))**5
        assert low5 <= high5 < 1 < low6 <= high6
        rows.append(dict(c=decimal(c),five_low=decimal(low5),five_high=decimal(high5),
                         six_low=decimal(low6),six_high=decimal(high6)))
    write_csv(OUT/f'{STEM}_multipliers.csv',rows)
    polygons=[dict(c=r['c'],five=r['five_low'],six=r['six_low']) for r in rows]
    polygons += [dict(c=r['c'],five=r['five_high'],six=r['six_high']) for r in reversed(rows)]
    write_csv(OUT/f'{STEM}_band_polygons.csv',polygons)
    with PROBES.open(encoding='utf-8') as f:
        selected=[r for r in csv.DictReader(f) if r['c']=='11/20' and r['depth']=='128']
    assert len(selected)==4
    lookup={(int(r['background_b']),int(r['probe_r'])):r for r in selected}
    bars=[]
    for x,b in enumerate((5,6),start=1):
        r5,r6=lookup[b,5],lookup[b,6]
        assert r5['q']==r6['q'] and r5['m']==r6['m']
        delta=Decimal(r6['output_m'])-Decimal(r5['output_m'])
        assert delta<0
        bars.append(dict(x=x,background_b=b,q=r5['q'],m=r5['m'],
                         five=r5['output_m'],six=r6['output_m'],six_minus_five=str(delta)))
    write_csv(OUT/f'{STEM}_cross_bars.csv',bars)
    (OUT/f'{STEM}.tex').write_text(TEX,encoding='utf-8')
    (OUT/f'{STEM}_caption.txt').write_text(CAPTION,encoding='utf-8')
    tools={name:shutil.which(name) for name in ('pdflatex','pdfinfo','pdffonts','pdfimages','pdftoppm')}
    assert all(tools.values()),tools
    build=subprocess.run([tools['pdflatex'],'-interaction=nonstopmode','-halt-on-error',
                          f'{STEM}.tex'],cwd=OUT,text=True,capture_output=True)
    (OUT/f'{STEM}_build_stdout.txt').write_text(build.stdout+build.stderr,encoding='utf-8')
    if build.returncode:
        raise RuntimeError(build.stdout[-4000:]+build.stderr)
    checks={}
    for name,args in [('pdfinfo',[]),('pdffonts',[]),('pdfimages',['-list'])]:
        result=subprocess.run([tools[name],*args,f'{STEM}.pdf'],cwd=OUT,
                              text=True,capture_output=True,check=True)
        checks[name]=result.stdout
    images=[line for line in checks['pdfimages'].splitlines() if line.strip() and line.lstrip()[0].isdigit()]
    assert not images,'PDF unexpectedly contains raster images'
    fonts=[line.split() for line in checks['pdffonts'].splitlines()[2:] if line.strip()]
    assert fonts and all(row[-5]=='yes' for row in fonts),checks['pdffonts']
    assert 'Type 3' not in checks['pdffonts']
    page=PdfReader(OUT/f'{STEM}.pdf').pages[0]
    width_mm=float(page.mediabox.width)*25.4/72
    height_mm=float(page.mediabox.height)*25.4/72
    assert abs(width_mm-180)<0.02,(width_mm,height_mm)
    subprocess.run([tools['pdftoppm'],'-r','600','-png','-singlefile',
                    f'{STEM}.pdf',f'{STEM}_600dpi'],cwd=OUT,check=True,capture_output=True)
    (OUT/f'{STEM}_checks.txt').write_text('\n\n'.join(k+'\n'+v for k,v in checks.items()),encoding='utf-8')
    manifest=dict(figure_width_mm=width_mm,figure_height_mm=height_mm,
        vector_pdf=True,raster_images_in_pdf=len(images),fonts_all_embedded=True,
        type3_fonts=False,preview_dpi=600,palette=['#0072B2','#D55E00'],
        typography_pt={'ticks':8,'axis_labels':9,'titles':9,'panel_labels':10},
        panel_a='Two-step local certificate bounds near m=0; no global claim',
        panel_b='Actual perfect-boundary depth-128 input backgrounds at c=.55',
        source_files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (CERT,PROBES)},
        new_simulations_performed=False,tail_probabilities_inferred=False,
        sources_verified=True,outputs=[f'{STEM}.pdf',f'{STEM}.tex',f'{STEM}_600dpi.png',
            f'{STEM}_multipliers.csv',f'{STEM}_band_polygons.csv',f'{STEM}_cross_bars.csv',f'{STEM}_caption.txt',f'{STEM}_checks.txt'])
    (OUT/f'{STEM}_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':
    main()
