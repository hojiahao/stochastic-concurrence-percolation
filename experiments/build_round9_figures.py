"""Build the two new Round-9 publication-grade vector PGFPlots figures:

1. quantum_landscape_reversal.pdf:
   (a) Unified (b, c) phase-boundary landscape for b = 2..40 comparing:
       - Effective-branch approximation (Wang et al.)
       - Sequential recovery exact analytical threshold 1 / (2 - (2/3)^(b-1))
       - Abort-on-rejection local transverse indicator (period-doubling / irregular upturn)
       - Active random-thinning abort indicator (b >= 14, theta <= 1 on identical 32,768-step window)
       - Odd-b deterministic majority voting (bilateral bit-flip QEC benchmark)
       - Kesten-Stigum / EKPS information-theoretic lower bound 1/sqrt(b)
   (b) Certified global failure-rule phase-boundary reversal at b = 6 across
       c in [0.530, 0.540], highlighting the rigorously certified closed
       reversal interval [267/500, 107/200] = [0.534, 0.535] where locally
       inferior abort-on-rejection persists while locally dominant sequential
       recovery undergoes global extinction.

2. quantum_rank4_werner.pdf:
   (a) Exact 4D Pauli-moment closure thresholds w_c for Werner states across
       b = 2..8 under bilateral Hadamard (H x H), DEJMPS (R_x(pi/2) x R_x(-pi/2)),
       and cyclic Clifford ((S H) x (S^dag H)) rotations.
   (b) Abrupt finite-depth transition in 64-layer tail-averaged conditional fidelity
       F_bar(w) after 10,000 exact layers for b = 5 and b = 6 (contrasting with rank-2
       continuous onset).

All outputs are pure vector PDFs (width 180 mm), embedded Helvetica fonts,
zero raster images, accompanied by 600 dpi PNG inspection copies and JSON manifests.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.protocol_variants import sequential_moment_step
from src.stochastic_tree import moment_step_stable

OUT = ROOT / "results" / "figures"
PAPER_FIGS = ROOT / "manuscript" / "figures"
LANDSCAPE_CSV = ROOT / "results" / "round9_global_landscape" / "branch_landscape.csv"
WERNER_TH_CSV = ROOT / "results" / "round9_rank4" / "werner_thresholds.csv"
WERNER_CURVES_CSV = ROOT / "results" / "round9_rank4" / "werner_curves.csv"
REP_DEJMPS_CSV = ROOT / "results" / "round10_rank4_ext" / "repeated_dejmps_werner.csv"
REVERSAL_CERT = ROOT / "results" / "round9_reversal" / "reversal_certificates.json"


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


PREAMBLE = r'''\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{amsmath}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\definecolor{blue}{HTML}{0072B2}
\definecolor{red}{HTML}{D55E00}
\definecolor{green}{HTML}{009E73}
\definecolor{ink}{HTML}{263238}
\definecolor{muted}{HTML}{697780}
\begin{document}
\begin{tikzpicture}[font=\fontsize{9}{10}\selectfont,text=ink]
\path[use as bounding box] (0,0) rectangle (180mm,82mm);
\pgfplotsset{base/.style={
 scale only axis,width=66mm,height=50mm,
 tick label style={font=\fontsize{8}{9}\selectfont,text=ink},
 label style={font=\fontsize{9}{10}\selectfont,text=ink},
 axis line style={black!55,line width=.45pt},
 tick style={black!55,line width=.4pt},tick align=outside,
 axis x line*=bottom,axis y line*=left,
 ymajorgrids=true,grid style={black!8,line width=.3pt},
 scaled ticks=false,legend style={draw=none,fill=white,fill opacity=0.88,text opacity=1,
 font=\fontsize{7.5}{8.5}\selectfont,cells={anchor=west},row sep=-1pt},
 every axis plot/.append style={line width=.95pt},clip=true}}
\node[anchor=west,font=\bfseries\fontsize{10}{11}\selectfont] at (3mm,76mm) {a};
\node[anchor=west,font=\bfseries\fontsize{10}{11}\selectfont] at (94mm,76mm) {b};
'''
ENDING = "\\end{tikzpicture}\n\\end{document}\n"

LANDSCAPE_TEX = PREAMBLE + r'''
\node[anchor=west,font=\fontsize{9}{10}\selectfont] at (15mm,76mm) {Branching landscape and benchmarks};
\node[anchor=west,font=\fontsize{9}{10}\selectfont] at (106mm,76mm) {Certified failure-rule reversal ($b=6$)};
\begin{axis}[base,at={(16mm,17mm)},anchor=south west,
 xmode=log,xmin=1.9,xmax=42,ymin=0.14,ymax=0.95,
 xtick={2,3,5,6,10,20,40},xticklabels={2,3,5,6,10,20,40},
 ytick={0.2,0.4,0.5,0.6,0.8},yticklabels={0.2,0.4,0.5,0.6,0.8},
 xlabel={Bulk branching number $b$},ylabel={Edge concurrence threshold $c$},
 legend style={at={(0.98,0.56)},anchor=south east,legend columns=2,
 column sep=2pt,font=\fontsize{6.6}{7.6}\selectfont}]
% Shaded Kesten-Stigum forbidden zone bc^2 <= 1
\addplot[fill=black!6,draw=none,forget plot]
 table[col sep=comma,x=b,y=c_ks_bound]{quantum_landscape_ks_poly.csv} \closedcycle;
% Regime separator lines at b=5.5 (period-2) and b=10.5 (period-4+/chaos)
\addplot[black!22,dotted,line width=.55pt,forget plot] coordinates {(5.5,0.14) (5.5,0.95)};
\addplot[black!22,dotted,line width=.55pt,forget plot] coordinates {(10.5,0.14) (10.5,0.95)};
\node[anchor=north,text=muted,font=\fontsize{6.5}{7.5}\selectfont] at (axis cs:3.2,0.94) {fixed};
\node[anchor=north,text=muted,font=\fontsize{6.5}{7.5}\selectfont] at (axis cs:7.6,0.94) {per.-2};
\node[anchor=north,text=muted,font=\fontsize{6.5}{7.5}\selectfont] at (axis cs:21,0.94) {per.-4+ / irreg.};
% Reference curves
\addplot[muted,densely dotted,line width=.9pt]
 table[col sep=comma,x=b,y=c_effective_branch]{quantum_landscape_main.csv};
\addlegendentry{Wang et al.\ (eff.)}
\addplot[green,dashed,line width=1.0pt]
 table[col sep=comma,x=b,y=c_seq_exact]{quantum_landscape_main.csv};
\addlegendentry{Seq.\ recovery}
\addplot[blue,line width=1.05pt]
 table[col sep=comma,x=b,y=c_abort_local]{quantum_landscape_main.csv};
\addlegendentry{Abort rule}
\addplot[red,densely dashdotted,line width=.95pt]
 table[col sep=comma,x=b,y=c_abort_thinned]{quantum_landscape_thinned.csv};
\addlegendentry{Thinned ($\theta\le 1$)}
\addplot[ink,line width=.8pt]
 table[col sep=comma,x=b,y=c_ks_bound]{quantum_landscape_main.csv};
\addlegendentry{EKPS $1/\sqrt{b}$}
\addplot[only marks,mark=asterisk,mark size=2.0pt,ink!80,line width=.7pt]
 table[col sep=comma,x=b,y=c_majority]{quantum_landscape_maj.csv};
\addlegendentry{Odd-$b$ maj.}
\end{axis}

\begin{axis}[base,at={(108mm,17mm)},anchor=south west,
 xmin=0.530,xmax=0.540,ymin=0,ymax=0.16,clip=false,
 xtick={0.530,0.532,0.534,0.536,0.538,0.540},
 xticklabel style={/pgf/number format/fixed,/pgf/number format/precision=3,
 /pgf/number format/fixed zerofill,font=\fontsize{7.5}{8.5}\selectfont},
 ytick={0,0.05,0.10,0.15},yticklabels={0,0.05,0.10,0.15},
 xlabel={Edge concurrence $c$},ylabel={Mean concurrence $m_n$},
 legend style={at={(0.02,0.97)},anchor=north west}]
% Certified reversal band [0.534, 0.535]
\addplot[fill=black!7,draw=none,forget plot]
 coordinates {(0.534,0) (0.535,0) (0.535,0.16) (0.534,0.16)} \closedcycle;
% Abort parity band
\addplot[fill=red!14,draw=none,forget plot]
 table[col sep=comma,x=c,y=m]{quantum_reversal_abort_poly.csv} \closedcycle;
% Vertical marker for exact sequential linear threshold 243/454
\addplot[green!70!black,dotted,line width=.7pt,forget plot]
 coordinates {(0.5352422907,0) (0.5352422907,0.16)};
\addplot[red,line width=1.0pt]
 table[col sep=comma,x=c,y=abort_even]{quantum_reversal_b6.csv};
\addlegendentry{Abort ($n=4096$)}
\addplot[red,dashed,line width=.9pt]
 table[col sep=comma,x=c,y=abort_odd]{quantum_reversal_b6.csv};
\addlegendentry{Abort ($n=4095$)}
\addplot[green,line width=1.1pt]
 table[col sep=comma,x=c,y=seq_even]{quantum_reversal_b6.csv};
\addlegendentry{Sequential ($n=4096$)}
\node[anchor=south west,text=green!70!black,font=\fontsize{7}{8}\selectfont]
 at (axis cs:0.5354,0.005) {$243/454$};
\node[anchor=south,text=ink,font=\fontsize{6.8}{7.8}\selectfont]
 at (axis cs:0.5345,0.161) {$[0.534,0.535]$};
\end{axis}
\node[anchor=west,text=muted,font=\fontsize{7.5}{8.5}\selectfont]
 at (16mm,5mm) {Shaded zone: all-branch extinction $bc^2\le 1$ (EKPS)};
\node[anchor=west,text=muted,font=\fontsize{7.5}{8.5}\selectfont]
 at (106mm,5mm) {Gray band: sequential extinct, abort persists};
''' + ENDING

WERNER_TEX = PREAMBLE + r'''
\node[anchor=west,font=\fontsize{9}{10}\selectfont] at (15mm,76mm) {Werner-state thresholds across rotations};
\node[anchor=west,font=\fontsize{9}{10}\selectfont] at (106mm,76mm) {Abrupt transition in average fidelity};
\begin{axis}[base,at={(16mm,17mm)},anchor=south west,
 xmin=1.8,xmax=8.2,ymin=0.835,ymax=0.986,
 xtick={2,3,4,5,6,7,8},
 ytick={0.84,0.86,0.88,0.90,0.92,0.94,0.96,0.98},yticklabels={0.84,0.86,0.88,0.90,0.92,0.94,0.96,0.98},
 xlabel={Bulk branching number $b$},ylabel={Numerical threshold $w_c$},
 legend style={at={(0.99,0.985)},anchor=north east,legend columns=2,
 column sep=2pt,font=\fontsize{6.3}{7.3}\selectfont}]
\addplot[blue,mark=*,mark size=1.6pt,line width=1.0pt]
 table[col sep=comma,x=b,y=hadamard]{quantum_werner_thresholds.csv};
\addlegendentry{Hadamard}
\addplot[red,dashed,mark=square*,mark size=1.5pt,line width=1.0pt]
 table[col sep=comma,x=b,y=dejmps]{quantum_werner_thresholds.csv};
\addlegendentry{DEJMPS batch}
\addplot[green,mark=triangle*,mark size=1.9pt,line width=1.05pt]
 table[col sep=comma,x=b,y=cyclic]{quantum_werner_thresholds.csv};
\addlegendentry{Cyclic Clifford}
\addplot[ink,densely dashdotted,mark=diamond*,mark size=1.9pt,line width=1.0pt]
 table[col sep=comma,x=b,y=repeated_dejmps]{quantum_werner_thresholds.csv};
\addlegendentry{Repeated DEJMPS}
\end{axis}

\begin{axis}[base,at={(108mm,17mm)},anchor=south west,
 xmin=0.88,xmax=0.96,ymin=0.20,ymax=1.00,
 xtick={0.88,0.90,0.92,0.94,0.96},
 xticklabel style={/pgf/number format/fixed,/pgf/number format/precision=2,
 /pgf/number format/fixed zerofill},
 ytick={0.25,0.50,0.75,1.00},yticklabels={0.25,0.50,0.75,1.00},
 xlabel={Link Werner parameter $w$},ylabel={Tail-averaged fidelity $\bar F$},
 legend style={at={(0.98,0.08)},anchor=south east}]
\addplot[black!35,dotted,line width=.7pt,forget plot]
 coordinates {(0.88,0.50) (0.96,0.50)};
\node[anchor=south,text=muted,font=\fontsize{7}{8}\selectfont]
 at (axis cs:0.907,0.51) {separability $\bar F=1/2$};
\addplot[green,line width=1.05pt]
 table[col sep=comma,x=w,y=cyclic_b6_tail64_avg]{quantum_werner_curves.csv};
\addlegendentry{Cyclic, $b=6$}
\addplot[blue,dashed,line width=1.0pt]
 table[col sep=comma,x=w,y=hadamard_b5_tail64_avg]{quantum_werner_curves.csv};
\addlegendentry{Hadamard, $b=5$}
\addplot[red,line width=1.0pt]
 table[col sep=comma,x=w,y=hadamard_b6_tail64_avg]{quantum_werner_curves.csv};
\addlegendentry{Hadamard, $b=6$}
\end{axis}
\node[anchor=west,text=muted,font=\fontsize{7.5}{8.5}\selectfont]
 at (16mm,5mm) {Link fidelity $F_{\rm link}=(1+3w)/4$; exact 4D Pauli recursion};
\node[anchor=west,text=muted,font=\fontsize{7.5}{8.5}\selectfont]
 at (108mm,5mm) {64-layer tail average after $10^4$ layers; steep transition at $w_c$};
''' + ENDING


def prepare_data():
    OUT.mkdir(parents=True, exist_ok=True)
    # 1. Landscape CSVs
    land = read_csv(LANDSCAPE_CSV)
    write_csv(OUT / "quantum_landscape_main.csv", land)
    ks_poly = [{"b": r["b"], "c_ks_bound": r["c_ks_bound"]} for r in land]
    ks_poly += [{"b": "40", "c_ks_bound": "0.14"}, {"b": "2", "c_ks_bound": "0.14"}]
    write_csv(OUT / "quantum_landscape_ks_poly.csv", ks_poly)
    thinned = [r for r in land if int(r["b"]) >= 14]
    write_csv(OUT / "quantum_landscape_thinned.csv", thinned)
    maj = [r for r in land if r["c_majority"] != "" and int(r["b"]) <= 21]
    write_csv(OUT / "quantum_landscape_maj.csv", maj)

    # 2. Reversal curve at b = 6 on c in [0.530, 0.540]
    cs = np.unique(np.r_[np.linspace(0.530, 0.540, 101), 0.534, 0.535, 243 / 454])
    rev_rows = []
    for c in cs:
        qa, ma = 1.0, 1.0
        qs, ms = 1.0, 1.0
        for n in range(1, 4097):
            qa, ma = moment_step_stable(qa, ma, float(c), 6)
            qs, ms = sequential_moment_step(qs, ms, float(c), 6)
            if n == 4095:
                ma_odd, ms_odd = ma, ms
        rev_rows.append({
            "c": format(float(c), ".12g"),
            "abort_odd": format(float(ma_odd), ".12g"),
            "abort_even": format(float(ma), ".12g"),
            "seq_odd": format(float(ms_odd), ".12g"),
            "seq_even": format(float(ms), ".12g"),
        })
    write_csv(OUT / "quantum_reversal_b6.csv", rev_rows)
    poly = [{"c": r["c"], "m": r["abort_odd"]} for r in rev_rows]
    poly += [{"c": r["c"], "m": r["abort_even"]} for r in rev_rows[::-1]]
    write_csv(OUT / "quantum_reversal_abort_poly.csv", poly)

    # 3. Werner threshold table pivoted by rotation + repeated binary DEJMPS
    wth = read_csv(WERNER_TH_CSV)
    by_b: dict[int, dict] = {}
    for r in wth:
        b = int(r["b"])
        by_b.setdefault(b, {"b": b})[r["rotation"]] = r["w_c"]
    for r in read_csv(REP_DEJMPS_CSV):
        b = int(r["b"])
        by_b.setdefault(b, {"b": b})["repeated_dejmps"] = r["w_c"]
    write_csv(OUT / "quantum_werner_thresholds.csv", [by_b[b] for b in sorted(by_b)])

    # 4. Werner fidelity curves (copy into OUT for PGFPlots cwd)
    shutil.copy2(WERNER_CURVES_CSV, OUT / "quantum_werner_curves.csv")


def compile_and_check(stem: str, tex: str, source_paths: list[Path]) -> dict:
    (OUT / f"{stem}.tex").write_text(tex, encoding="utf-8")
    tools = {name: shutil.which(name) for name in ("pdflatex", "pdfinfo", "pdffonts", "pdfimages", "pdftoppm")}
    assert all(tools.values()), tools
    res = subprocess.run(
        [tools["pdflatex"], "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"],
        cwd=OUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
    )
    (OUT / f"{stem}_build_stdout.txt").write_text(res.stdout + res.stderr, encoding="utf-8")
    if res.returncode:
        raise RuntimeError(res.stdout[-5000:] + res.stderr)
    checks = {}
    for name, args in [("pdfinfo", []), ("pdffonts", []), ("pdfimages", ["-list"])]:
        checks[name] = subprocess.run(
            [tools[name], *args, f"{stem}.pdf"],
            cwd=OUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            check=True,
        ).stdout
    images = [line for line in checks["pdfimages"].splitlines() if line.strip() and line.lstrip()[0].isdigit()]
    fonts = [line.split() for line in checks["pdffonts"].splitlines()[2:] if line.strip()]
    assert not images, images
    assert fonts and all(row[-5] == "yes" for row in fonts), checks["pdffonts"]
    assert "Type 3" not in checks["pdffonts"]
    page = PdfReader(OUT / f"{stem}.pdf").pages[0]
    width = float(page.mediabox.width) * 25.4 / 72
    height = float(page.mediabox.height) * 25.4 / 72
    assert abs(width - 180) < 0.02, (width, height)
    subprocess.run(
        [tools["pdftoppm"], "-r", "600", "-png", "-singlefile", f"{stem}.pdf", f"{stem}_600dpi"],
        cwd=OUT,
        capture_output=True,
        check=True,
    )
    shutil.copy2(OUT / f"{stem}.pdf", PAPER_FIGS / f"{stem}.pdf")
    manifest = {
        "stem": stem,
        "width_mm": width,
        "height_mm": height,
        "vector_only": True,
        "embedded_fonts": True,
        "raster_images": 0,
        "sources_sha256": {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), *source_paths]
        },
    }
    (OUT / f"{stem}_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    prepare_data()
    m1 = compile_and_check("quantum_landscape_reversal", LANDSCAPE_TEX, [LANDSCAPE_CSV, REVERSAL_CERT])
    m2 = compile_and_check("quantum_rank4_werner", WERNER_TEX, [WERNER_TH_CSV, WERNER_CURVES_CSV, REP_DEJMPS_CSV])
    print(json.dumps({"figures": [m1, m2]}, indent=2))


if __name__ == "__main__":
    main()
