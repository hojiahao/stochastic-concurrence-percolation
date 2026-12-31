"""Write PGFPlots source/data and compile a vector-only validation PDF."""
import csv
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / "results" / "stochastic_protocol_v1" / "finite_depth_moments.csv"
    with source.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for depth in (16, 64, 1024):
        selected = [r for r in rows if int(r["cavity_depth"]) == depth]
        with (OUT / f"moments_{depth}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("c", "m"))
            writer.writeheader()
            writer.writerows({"c": r["c"], "m": r["cavity_m"]} for r in selected)
    tex = r"""\documentclass[tikz,border=5pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
\definecolor{navy}{HTML}{0072B2}
\definecolor{orange}{HTML}{D55E00}
\definecolor{sky}{HTML}{56B4E9}
\definecolor{muted}{HTML}{87939B}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
 group style={group size=3 by 1,horizontal sep=1.15cm},
 width=5.7cm,height=5.3cm,
 tick label style={font=\fontsize{8}{9}\selectfont},
 label style={font=\fontsize{9}{10}\selectfont},
 title style={font=\fontsize{9}{10}\selectfont,align=center},
 axis line style={black!65,line width=.45pt},tick style={black!65},
 tick align=outside,axis x line*=bottom,axis y line*=left,
 ymajorgrids=true,grid style={black!7},
 legend style={draw=none,fill=none,font=\fontsize{7}{8}\selectfont,
  cells={anchor=west},row sep=0pt},
 every axis plot/.append style={line width=1.05pt}]
\nextgroupplot[title={Self-averaging baseline},
 xlabel={Node degree $k$},ylabel={Threshold $c_{\mathrm{th}}$},
 xmin=2.6,xmax=11.4,ymin=.70,ymax=.83,xtick={3,5,7,9,11},
 legend pos=north east]
\addplot[navy,mark=*,mark size=1.7pt] table[col sep=comma,x=degree,y=threshold]
 {../self_averaging_v1/thresholds.csv};
\addlegendentry{Recomputed}
\addplot[orange,only marks,mark=o,mark size=3pt,line width=.65pt]
 table[col sep=comma,x=degree,y=table3] {../self_averaging_v1/thresholds.csv};
\addlegendentry{Published Table 3}
\nextgroupplot[title={Binary stochastic protocol},
 xlabel={Elementary concurrence $c$},ylabel={Unconditional mean $m_n$},
 xmin=.65,xmax=1,ymin=0,ymax=1.03,xtick={.7,.8,.9,1},legend pos=north west]
\addplot[muted] table[col sep=comma,x=c,y=m] {moments_16.csv};
\addlegendentry{$n=16$}
\addplot[sky] table[col sep=comma,x=c,y=m] {moments_64.csv};
\addlegendentry{$n=64$}
\addplot[navy] table[col sep=comma,x=c,y=m] {moments_1024.csv};
\addlegendentry{$n=1024$}
\addplot[orange,densely dashed,domain=.750001:1,samples=160]
 {sqrt((2*x-1)*(4*x-3))/(x*x)};
\addlegendentry{Known Fitch limit}
\draw[black!40,densely dotted] (axis cs:.75,0)--(axis cs:.75,1.03);
\nextgroupplot[title={Same moments, different tails},
 ylabel={Probability / mean},ymin=0,ymax=.83,
 ybar,bar width=9pt,xmin=-.55,xmax=2.55,
 xtick={0,1,2},xticklabels={$q'$,$m'$,$\Pr(C\ge .85)$},
 legend style={at={(.5,1)},anchor=north,cells={anchor=west}},
 legend image code/.code={\draw[#1,draw=none] (0cm,-.08cm) rectangle (.22cm,.08cm); }]
\addplot[fill=navy,draw=none] coordinates {(0,.625)(1,.5)(2,.495)};
\addlegendentry{Full input distribution}
\addplot[fill=orange!80,draw=none] coordinates {(0,.625)(1,.5)(2,0)};
\addlegendentry{Conditional-mean input}
\end{groupplot}
\node[anchor=south west,font=\bfseries\small] at ([xshift=-29pt,yshift=11pt]group c1r1.north west) {a};
\node[anchor=south west,font=\bfseries\small] at ([xshift=-29pt,yshift=11pt]group c2r1.north west) {b};
\node[anchor=south west,font=\bfseries\small] at ([xshift=-29pt,yshift=11pt]group c3r1.north west) {c};
\end{tikzpicture}
\end{document}
"""
    (OUT / "first_validation.tex").write_text(tex, encoding="utf-8")
    run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                          "first_validation.tex"], cwd=OUT, capture_output=True, text=True)
    (OUT / "build_stdout.txt").write_text(run.stdout + run.stderr, encoding="utf-8")
    if run.returncode:
        print((run.stdout + run.stderr)[-4000:])
        raise SystemExit(run.returncode)
    print(str(OUT / "first_validation.pdf"))


if __name__ == "__main__":
    main()
