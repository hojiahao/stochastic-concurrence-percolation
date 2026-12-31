"""Generate exploratory PGFPlots inputs; no manuscript changes."""
import csv
from pathlib import Path
HERE=Path(__file__).resolve().parent
def read(name):
 with (HERE/name).open(encoding='utf-8') as f:return list(csv.DictReader(f))
axis={int(r['b']):r for r in read('axis_diagnostics.csv') if r['depth']=='32768'}
bands={int(r['b']):r for r in read('finite_depth_detection_bands.csv') if r['depth']=='32768'}
refs={int(r['b']):r for r in read('classical_information_references.csv')}
with (HERE/'comparison_plot.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=['b','c_lin','c_KS','c_majority','finite_depth_first_c']);w.writeheader()
 for b in axis:
  w.writerow({'b':b,'c_lin':axis[b]['c_lin_sampled'],
   'c_KS':refs[b]['c_KS_full_leaf_classical'],'c_majority':refs[b]['c_recursive_majority_fair_tie'],
   'finite_depth_first_c':bands[b]['first_c_tailmean_ge_1e6']})
tex=r'''\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{amsmath,pgfplots}
\pgfplotsset{compat=1.18}
\definecolor{blue}{HTML}{0072B2}
\definecolor{orange}{HTML}{D55E00}
\definecolor{green}{HTML}{009E73}
\definecolor{ink}{HTML}{263238}
\begin{document}
\begin{tikzpicture}[font=\fontsize{9}{10}\selectfont,text=ink]
\path[use as bounding box] (0,0) rectangle (180mm,86mm);
\pgfplotsset{base/.style={scale only axis,width=65mm,height=48mm,
 tick label style={font=\fontsize{8}{9}\selectfont},label style={font=\fontsize{9}{10}\selectfont},
 axis line style={black!55,line width=.45pt},tick style={black!55,line width=.4pt},
 tick align=outside,axis x line*=bottom,axis y line*=left,ymajorgrids=true,
 grid style={black!8,line width=.3pt},scaled ticks=false,
 legend style={draw=none,fill=none,font=\fontsize{7}{8}\selectfont,cells={anchor=west}},
 every axis plot/.append style={line width=.9pt}}}
\node[anchor=west,font=\bfseries] at (3mm,79mm) {a};
\node[anchor=west] at (12mm,79mm) {Zero-quality availability axis};
\node[anchor=west,font=\bfseries] at (94mm,79mm) {b};
\node[anchor=west] at (103mm,79mm) {Different diagnostic thresholds};
\begin{axis}[base,at={(16mm,24mm)},anchor=south west,
 xmin=1.5,xmax=40.5,ymin=0,ymax=.72,xtick={2,10,20,30,40},
 xlabel={Branch count $b$},ylabel={Availability $q_n$},ytick={0,.2,.4,.6}]
\addplot[only marks,mark=*,mark size=.35pt,blue,opacity=.55,
 restrict x to domain=2:40] table[col sep=comma,x=b,y=q]{axis_tail.csv};
\end{axis}
\begin{axis}[base,at={(108mm,24mm)},anchor=south west,
 xmode=log,log basis x=10,xmin=2,xmax=100,ymin=.07,ymax=1.03,
 xtick={2,5,10,20,40,100},xticklabels={2,5,10,20,40,100},
 xlabel={Branch count $b$},ylabel={Edge parameter $c$},
 legend style={at={(.98,.97)},anchor=north east}]
\addplot[blue] table[col sep=comma,x=b,y=c_lin]{comparison_plot.csv};
\addlegendentry{Sampled axis $c_{\rm lin}$}
\addplot[orange,only marks,mark=o,mark size=1.6pt]
 table[col sep=comma,x=b,y=finite_depth_first_c]{comparison_plot.csv};
\addlegendentry{Finite-depth detection$^{\dagger}$}
\addplot[green,densely dashed] table[col sep=comma,x=b,y=c_majority]{comparison_plot.csv};
\addlegendentry{Classical recursive majority}
\addplot[black!60,densely dotted] table[col sep=comma,x=b,y=c_KS]{comparison_plot.csv};
\addlegendentry{Classical full-leaf KS}
\end{axis}
\node[anchor=west,font=\fontsize{7}{8}\selectfont,text=black!65] at (4mm,10mm)
 {$^{\dagger}$First grid point with tail-average $m\ge 10^{-6}$; $N=32768$, grid spacing $0.01$.};
\node[anchor=west,font=\fontsize{7}{8}\selectfont,text=black!65] at (4mm,5mm)
 {Exploratory finite-depth diagnostics. Classical references have different information access; no quantum optimality claim.};
\end{tikzpicture}
\end{document}
'''
(HERE/'branching_diagnostics.tex').write_text(tex,encoding='utf-8')
