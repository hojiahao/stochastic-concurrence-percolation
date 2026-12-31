"""Build the original manuscript schematic with LaTeX/TikZ; no raster assets."""
from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"
STEM = "quantum_protocol"
TEX = r"""\documentclass[tikz,border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath,amssymb}
\usetikzlibrary{arrows.meta,calc}
\definecolor{blue}{HTML}{0072B2}
\definecolor{orange}{HTML}{D55E00}
\definecolor{graytext}{HTML}{555555}
\definecolor{linegray}{HTML}{B9BEC3}
\begin{document}
\begin{tikzpicture}[x=1mm,y=1mm,>=Latex,
 font=\sffamily\fontsize{8}{10}\selectfont,
 line width=.55pt,
 card/.style={rounded corners=1.5mm,draw=linegray,fill=white,align=center},
 flowbox/.style={card,draw=blue!55,fill=blue!6},
 arrow/.style={->,draw=graytext,line width=.65pt}]
\path[use as bounding box] (0,0) rectangle (180,83);
\node[anchor=north west,font=\sffamily\bfseries\fontsize{10}{11}\selectfont] at (1,82) {a};
\node[anchor=north west,font=\sffamily\bfseries\fontsize{9}{10}\selectfont] at (7,81.5) {Independent inputs};
\node[anchor=north west,font=\sffamily\bfseries\fontsize{10}{11}\selectfont] at (59,82) {b};
\node[anchor=north west,font=\sffamily\bfseries\fontsize{9}{10}\selectfont] at (65,81.5) {Declared failure rule};
\node[anchor=north west,font=\sffamily\bfseries\fontsize{10}{11}\selectfont] at (126,82) {c};
\node[anchor=north west,font=\sffamily\bfseries\fontsize{9}{10}\selectfont] at (132,81.5) {What survives?};
\draw[linegray!65] (55,9) -- (55,74);
\draw[linegray!65] (122,9) -- (122,74);

\foreach \yy/\lab in {66/1,50/2,18/b}{
 \node[card,minimum width=29mm,minimum height=11mm,fill=blue!5,draw=blue!45] (child\lab) at (17,\yy) {Present\quad $C_{\lab}$};
 \draw[arrow,blue] (child\lab.east) -- (51,\yy);
 \node[above,text=graytext,font=\sffamily\fontsize{8}{9}\selectfont] at (42,\yy) {$\times c$};
}
\node[card,minimum width=29mm,minimum height=11mm,dashed,fill=black!2] at (17,34) {Absent};
\draw[dashed,linegray] (32,34) -- (51,34);
\node[text=graytext,align=center,font=\sffamily\fontsize{8}{9}\selectfont] at (27,5) {Disjoint resources; public records};

\node[flowbox,minimum width=52mm,minimum height=10mm] (select) at (88,67) {Swap through incoming links\\and skip absent inputs};
\node[flowbox,minimum width=52mm,minimum height=11mm] (purify) at (88,49) {Bilateral purification at $v,T$\\in a fixed order};
\draw[arrow] (select.south) -- (purify.north);
\node[card,draw=blue!60,fill=blue!8,minimum width=24mm,minimum height=13mm] (accept) at (74,23) {All accept\\Retain pair};
\node[card,draw=orange!65,fill=orange!8,minimum width=26mm,minimum height=13mm] (reject) at (103,23) {First rejection\\Abort module};
\draw[arrow,blue] (purify.south) -- ++(0,-5) -| (accept.north);
\draw[arrow,orange] (purify.south) -- ++(0,-5) -| (reject.north);
\node[text=graytext,font=\sffamily\fontsize{8}{9}\selectfont] at (88,5) {No refill, retry or recovery};

\node[card,minimum width=50mm,minimum height=15mm,fill=blue!5,draw=blue!40,align=left] at (153,64) {Availability\\$q_n=\Pr(A_n)$};
\node[card,minimum width=50mm,minimum height=15mm,fill=blue!5,draw=blue!40,align=left] at (153,44) {Unconditional mean\\$m_n=\mathbb E[C_n\mathbf 1_{A_n}]$};
\node[card,minimum width=50mm,minimum height=15mm,fill=orange!6,draw=orange!45,align=left] at (153,24) {Certified quality\\$H_n(h)=\Pr(A_n,C_n\ge h)$};
\node[text=graytext,font=\sffamily\fontsize{8}{9}\selectfont] at (153,5) {Quality is conditional on the record};
\end{tikzpicture}
\end{document}
"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tex = OUT / f"{STEM}.tex"
    tex.write_text(TEX, encoding="utf-8")
    result = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
        cwd=OUT, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode:
        raise RuntimeError(result.stdout[-7000:])
    pdf = OUT / f"{STEM}.pdf"
    subprocess.run(["pdftoppm", "-r", "600", "-png", "-singlefile", str(pdf), str(OUT / f"{STEM}_600dpi")], check=True, capture_output=True)
    checks = {}
    for utility in ("pdfinfo", "pdffonts", "pdfimages"):
        args = [utility] + (["-list"] if utility == "pdfimages" else []) + [str(pdf)]
        checks[utility] = subprocess.run(args, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    (OUT / f"{STEM}_checks.txt").write_text("\n".join(checks.values()), encoding="utf-8")
    manifest = {"method": "Original LaTeX/TikZ schematic", "width_mm": 180, "height_mm": 83,
                "raster_preview_dpi": 600, "palette": ["#0072B2", "#D55E00", "#555555"],
                "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
                "tex_sha256": hashlib.sha256(tex.read_bytes()).hexdigest()}
    (OUT / f"{STEM}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(pdf)


if __name__ == "__main__":
    main()
