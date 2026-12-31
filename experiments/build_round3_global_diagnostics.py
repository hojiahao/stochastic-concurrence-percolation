"""Build a vector PGFPlots diagnostic from independently regenerated data."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from round3_large_b_orbits import step

OUT = ROOT / "results" / "figures"
STEM = "round3_global_diagnostics"


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    b = np.arange(2, 65, dtype=float)
    q = np.ones_like(b)
    for _ in range(32768):
        q = step(q, b)
    points = []
    # The last 64 consecutive points of the same 8192-depth measurement window.
    for i in range(8192):
        if i >= 8192 - 64:
            points.extend({"b": int(bb), "depth": 32768 + i, "q": float(qq)} for bb, qq in zip(b, q))
        q = step(q, b)
    write_csv(OUT / f"{STEM}_orbits.csv", points)
    # Resolve the square-root onset while remaining strictly inside A < 5/7.
    A = .5 + (5 / 7 - .5) * (1 - np.linspace(1, 1e-6, 601) ** 2)
    D = 16 * A * A - 12 * A + 5
    c = 3 / D
    m = np.sqrt(4 * (A - 1) * (7 * A - 5) * D * D / 27)
    branch = sorted([{"A": float(a), "c": float(cc), "m": float(mm)} for a, cc, mm in zip(A, c, m)], key=lambda r: r["c"])
    write_csv(OUT / f"{STEM}_branch.csv", branch)
    # Verify the physical branch against the original b=3 moment map.
    qq = 2 * (1 - A)
    x = c * m / 2
    Q = (A + x)**3 + (A - x)**3 - 2 * (1 - qq)**3
    M = (A + x)**3 - (A - x)**3
    residual = float(max(np.max(np.abs(Q - qq)), np.max(np.abs(M - m))))
    if residual > 1e-12 or np.any(m > qq + 1e-12):
        raise RuntimeError("Physical fixed branch check failed")
    tex = r"""\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\usepackage{graphicx}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.18}
\definecolor{navy}{HTML}{0072B2}
\definecolor{orange}{HTML}{D55E00}
\definecolor{muted}{HTML}{697780}
\begin{document}
\resizebox{180mm}{!}{%
\begin{tikzpicture}
\begin{groupplot}[
group style={group size=2 by 1,horizontal sep=1.5cm},
width=8.1cm,height=6.05cm,
tick label style={font=\fontsize{8}{9}\selectfont},
label style={font=\fontsize{9}{10}\selectfont},
title style={font=\fontsize{9}{10}\selectfont},
axis line style={black!65,line width=.45pt},tick style={black!65},
tick align=outside,axis x line*=bottom,axis y line*=left,
ymajorgrids=true,grid style={black!7},
every axis plot/.append style={line width=1.15pt},
scaled ticks=false]
\nextgroupplot[title={Zero-quality boundary dynamics},
xlabel={Branching factor $b$},ylabel={Existence probability $q_n$},
xmin=1,xmax=65,ymin=0,ymax=.72,
xtick={2,10,20,30,40,50,64},ytick={0,.2,.4,.6}]
\addplot[only marks,mark=*,mark size=.35pt,navy,opacity=.62]
table[col sep=comma,x=b,y=q]{round3_global_diagnostics_orbits.csv};
\node[anchor=north east,font=\fontsize{8}{9}\selectfont,text=muted]
at (rel axis cs:.97,.96) {$m=0,\quad q_0=1$};
\node[anchor=north east,font=\fontsize{7}{8}\selectfont,text=muted]
at (rel axis cs:.97,.87) {64 terminal tree-depth iterates};
\nextgroupplot[title={Physical positive fixed-point branch},
xlabel={Edge concurrence $c$},ylabel={Fixed-point mean $m_\star$},
xmin=.60,xmax=1.01,ymin=-.025,ymax=1.06,
xtick={.6,.7,.8,.9,1},ytick={0,.25,.5,.75,1}]
\addplot[orange,densely dashed,line width=.85pt]
coordinates {(.6533333333333333,0) (.6533333333333333,1.015)};
\addplot[navy] table[col sep=comma,x=c,y=m]{round3_global_diagnostics_branch.csv};
\addplot[only marks,mark=o,mark size=2.1pt,orange,line width=.9pt,
mark options={fill=white}] coordinates {(.6533333333333333,0)};
\node[anchor=north west,font=\fontsize{8}{9}\selectfont,text=orange,align=left]
at (axis cs:.666,1.015) {$c_0=49/75$};
\node[anchor=south east,font=\fontsize{8}{9}\selectfont,text=muted,align=right]
at (rel axis cs:.97,.09) {$b=3$\\Locally stable branch};
\end{groupplot}
\node[anchor=south west,font=\bfseries\fontsize{11}{12}\selectfont]
at ([xshift=-30pt,yshift=11pt]group c1r1.north west) {a};
\node[anchor=south west,font=\bfseries\fontsize{11}{12}\selectfont]
at ([xshift=-30pt,yshift=11pt]group c2r1.north west) {b};
\end{tikzpicture}%
}
\end{document}
"""
    (OUT / f"{STEM}.tex").write_text(tex, encoding="utf-8")
    commands = [
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{STEM}.tex"],
        ["pdffonts", f"{STEM}.pdf"],
        ["pdfimages", "-list", f"{STEM}.pdf"],
        ["pdfinfo", f"{STEM}.pdf"],
        ["pdftoppm", "-png", "-r", "600", "-singlefile", f"{STEM}.pdf", f"{STEM}_600dpi"],
    ]
    checks = {}
    for command in commands:
        result = subprocess.run(command, cwd=OUT, capture_output=True, text=True)
        checks[command[0]] = result.stdout + result.stderr
        if result.returncode:
            raise RuntimeError(checks[command[0]][-5000:])
    (OUT / f"{STEM}_checks.txt").write_text("\n\n".join(f"{k}\n{v}" for k, v in checks.items()), encoding="utf-8")
    caption = """Zero-quality boundary dynamics and the physical positive fixed-point branch.
(a) For each integer branching factor b=2,...,64, the last 64 consecutive points
of an 8192-depth measurement window are shown after 32768 burn-in iterations
of f_b(q)=2[(1-q/2)^b-(1-q)^b], starting at q0=1 on the invariant boundary m=0.
The index denotes tree depth, not physical time. Higher-period windows and
irregular-looking orbit sets are diagnostics; this panel alone does not prove chaos.
(b) The exact b=3 positive fixed-point branch is parameterized by A in [1/2,5/7),
D=16A^2-12A+5, c=3/D, and m*=sqrt[4(A-1)(7A-5)D^2/27].
The dashed line and open marker locate c0=49/75. The branch is unique and locally
stable in its physical domain; neither its existence nor local stability establishes
global convergence from q0=m0=1. No global extinction boundary is depicted.

This is a vector PDF: DPI does not constrain its vector geometry. The companion PNG
is rasterized at 600 dpi. Width: 180 mm. Colors: #0072B2 and #D55E00, matching round 2.
"""
    (OUT / f"{STEM}_caption.txt").write_text(caption, encoding="utf-8")
    (OUT / f"{STEM}_manifest.json").write_text(json.dumps({
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "orbit_script_sha256": hashlib.sha256((ROOT / "experiments" / "round3_large_b_orbits.py").read_bytes()).hexdigest(),
        "burn_in": 32768, "measure": 8192, "terminal_points_per_branch": 64,
        "fixed_branch_parameter_samples": len(branch), "fixed_branch_residual": residual,
        "global_boundary_omitted": True, "width_mm": 180, "preview_dpi": 600,
        "pdf_sha256": hashlib.sha256((OUT / f"{STEM}.pdf").read_bytes()).hexdigest(),
    }, indent=2), encoding="utf-8")
    print(str(OUT / f"{STEM}.pdf"))


if __name__ == "__main__":
    main()
