"""LaTeX/PGFPlots vector figure from completed round-two calculations."""
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.stochastic_tree import moment_step_stable
from src.protocol_variants import sequential_moment_step

OUT = ROOT / "results" / "figures"


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    with (ROOT / "results/round2_scan/finite_window_onsets.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    for name in ("available_abort", "sequential_recovery"):
        write(f"round2_onset_{name}.csv", [r for r in rows if r["protocol"] == name])
    qa = ma = qr = mr = 1.
    trace = []
    for depth in range(31):
        trace.append({"depth": depth, "abort_m": ma, "recovery_m": mr})
        qa, ma = moment_step_stable(qa, ma, .6, 6)
        qr, mr = sequential_moment_step(qr, mr, .6, 6)
    write("round2_depth_trace.csv", trace)
    gates = []
    for f in np.linspace(.85, .9999, 401):
        h = 2*f-1
        gates.append({"F": f,
            "cavity": max(.75, (1+np.tanh(np.arctanh(h)/2)**2)/2),
            "root": max(.75, (1+np.tanh(np.arctanh(h)/3)**2)/2)})
    write("round2_quality_gates.csv", gates)
    tex = r"""\documentclass[tikz,border=5pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
\definecolor{navy}{HTML}{0072B2}
\definecolor{orange}{HTML}{D55E00}
\definecolor{green}{HTML}{009E73}
\definecolor{purple}{HTML}{CC79A7}
\definecolor{muted}{HTML}{697780}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
group style={group size=3 by 1,horizontal sep=1.2cm},
width=5.7cm,height=5.25cm,
tick label style={font=\fontsize{8}{9}\selectfont},
label style={font=\fontsize{9}{10}\selectfont},
title style={font=\fontsize{9}{10}\selectfont,align=center},
axis line style={black!65,line width=.45pt},tick style={black!65},
tick align=outside,axis x line*=bottom,axis y line*=left,
ymajorgrids=true,grid style={black!7},
legend style={draw=none,fill=none,font=\fontsize{7}{8}\selectfont,
cells={anchor=west},row sep=1pt},
every axis plot/.append style={line width=1.05pt}]
\nextgroupplot[title={Finite-depth onset comparison},
xlabel={Node degree $k$},ylabel={Concurrence parameter $c$},
xmin=2.7,xmax=11.3,ymin=.44,ymax=.96,xtick={3,5,7,9,11},
legend pos=north east]
\addplot[muted,densely dashed,mark=o,mark size=2pt]
table[col sep=comma,x=degree,y=threshold]{../self_averaging_v1/thresholds.csv};
\addlegendentry{Original closure}
\addplot[navy,mark=*,mark size=1.6pt]
table[col sep=comma,x=degree_k,y=first_positive_c]{round2_onset_available_abort.csv};
\addlegendentry{Abort, $n=8192$}
\addplot[orange,dashdotted,mark=square*,mark size=1.5pt]
table[col sep=comma,x=degree_k,y=first_positive_c]{round2_onset_sequential_recovery.csv};
\addlegendentry{Recover, $n=8192$}
\nextgroupplot[title={Odd and even tree depths},
xlabel={Tree depth $n$},ylabel={Unconditional mean $m_n$},
xmin=0,xmax=30,ymin=.25,ymax=1.03,xtick={0,10,20,30},
legend pos=north east]
\addplot[navy,mark=*,mark size=1.1pt]
table[col sep=comma,x=depth,y=abort_m]{round2_depth_trace.csv};
\addlegendentry{Abort}
\addplot[orange,dashdotted]
table[col sep=comma,x=depth,y=recovery_m]{round2_depth_trace.csv};
\addlegendentry{Recover}
\node[anchor=south east,font=\fontsize{7}{8}\selectfont,text=muted]
at (rel axis cs:.98,.65) {$b=6,\ c=0.6$};
\nextgroupplot[title={Quality-gate boundary},
xlabel={Required fidelity $F_{\min}$},ylabel={Critical edge parameter $c_*$},
xmin=.85,xmax=1,ymin=.73,ymax=1,xtick={.85,.9,.95,1},
legend pos=north west]
\addplot[green]
table[col sep=comma,x=F,y=cavity]{round2_quality_gates.csv};
\addlegendentry{Cavity, $b=2$}
\addplot[purple,densely dashed]
table[col sep=comma,x=F,y=root]{round2_quality_gates.csv};
\addlegendentry{Root degree $k=3$}
\end{groupplot}
\node[anchor=south west,font=\bfseries\small] at ([xshift=-29pt,yshift=11pt]group c1r1.north west) {a};
\node[anchor=south west,font=\bfseries\small] at ([xshift=-29pt,yshift=11pt]group c2r1.north west) {b};
\node[anchor=south west,font=\bfseries\small] at ([xshift=-29pt,yshift=11pt]group c3r1.north west) {c};
\end{tikzpicture}
\end{document}
"""
    (OUT / "round2_validation.tex").write_text(tex, encoding="utf-8")
    result = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                             "round2_validation.tex"], cwd=OUT, text=True,
                            capture_output=True)
    (OUT / "round2_build_stdout.txt").write_text(result.stdout+result.stderr, encoding="utf-8")
    if result.returncode:
        print((result.stdout+result.stderr)[-4000:])
        raise SystemExit(result.returncode)
    preview = subprocess.run(["pdftoppm", "-png", "-r", "600", "-singlefile",
                              "round2_validation.pdf", "round2_validation_600dpi"],
                             cwd=OUT, capture_output=True, text=True)
    if preview.returncode:
        raise RuntimeError(preview.stderr)
    print(str(OUT / "round2_validation.pdf"))


if __name__ == "__main__":
    main()
