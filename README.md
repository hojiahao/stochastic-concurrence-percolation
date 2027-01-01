# Beyond Self-Averaging

Research code and data for **Beyond Self-Averaging: Critical Behavior of
Mixed-State Entanglement Percolation under Stochastic Purification**, by Jiahao He.

This `v0.3.1` release accompanies the restructured manuscript. It is a
research artifact, not an accepted publication. Exact results concern declared
instruments on independent, resource-disjoint tree modules with a jointly
operable target meganode (ideal local operations for the rank-two theorems,
and bilateral two-qubit depolarizing CNOT gate noise under ideal single-qubit
rotations, measurements, and swapping for the rank-four noisy-CNOT closure).
Remote halves used in bilateral purification must be accessible within that
common target. Separated boundary laboratories, shared resources and
finite-memory scheduling have different physical permissions.

This release freezes all verified code, exact rational certificates, density-matrix
audits, numerical tables, and vector figure sources across `results/quantum_upgrade_*`,
`results/round9_*`, and `results/round10_*`, together with all 9 vector manuscript
figures, `REPRODUCIBILITY.md` (theorem/figure-to-script index), and all 114 unit
tests in `tests/` (including `tests/test_bell_diagonal.py` and
`tests/test_round10_extensions.py`).

## Install and test

Python 3.10 or newer is recommended. Run from the repository root:

```sh
python -m venv .venv
# Activate the environment using your shell's activation command.
python -m pip install -r requirements.txt
python -m pytest tests -q
```

`requirements.txt` records versions in the export environment. Numerical and
symbolic checks use NumPy, SciPy, SymPy and mpmath. Figure rendering additionally
uses pypdf, Pillow, pdfLaTeX, TikZ/PGFPlots and Poppler command-line utilities.
Saved PDFs are vector figures; raster previews are not figure inputs.

## Results and scope of this release

* **Rank-two global boundary and branching feedback.** Within the rank-two cone,
  `c*=49/75` separates extinction for every physical initial state at and below
  the boundary from persistence for every strictly positive initial mean above it,
  with continuous onset (`limsup m_n^2 <= 500(c-c*)`) and exact local square-root
  equilibrium amplitude `63281250/15647317` (`experiments/verify_three_branch_upgrade.py`,
  `results/round9_global_landscape/compute_landscape.py`). Exact rational Bernstein
  certificates separate `b=5` extinction from `b=6` persistence across `[0.54, 0.555]`.
  Across `b=2..40` (evaluated uniformly from `q_0=1`), `compute_landscape.py` and
  `results/quantum_upgrade_branching/` compare abort, active random thinning
  (`theta <= 1`, re-evaluated on the identical 32,768-step window), sequential recovery, odd-`b` majority voting, effective-branch
  thresholds, EKPS (`1/sqrt(b)`), and matched leaf-resource budgets; high-branch
  irregular orbits are finite-window diagnostics and do not prove chaos.
* **Double failure-rule reversal.** Exact rational Bernstein and interval-box
  certificates prove a double asymptotic phase-boundary reversal across closed
  intervals: at `b=3`, on `[13/20, 49/75]` abort vanishes while sequential recovery
  persists (`inf_n m_n >= 1/3200`); at `b=6`, on `[267/500, 107/200]`
  (`[0.534, 0.535]`) sequential recovery vanishes from every physical initial
  state while available-input abort persists uniformly (`inf_n m_n >= 641601/10^11`,
  sharpened to `> 3/100` at `c=267/500`). See
  `results/round9_reversal/certify_reversal.py` and
  `results/quantum_upgrade_recovery/`.
* **Record-certified fidelity boundaries and deterministic rare-tail check.**
  Exact strict fidelity thresholds and vanishing endpoint probabilities are
  established for `b=3` bulk modules and a 4-input root, with directed rational
  `N >= 6` upper bounds at `c=21/31` (`results/round8_quality_theory/`).
  `results/round9_deterministic_tails/deterministic_solver.py` provides an
  `O(b M^2)` moment-preserving deterministic 1D transfer-operator check
  (moment error `<= 7.2e-16`) and an exact rational correlated-error perturbation
  respecting quantum no-cloning.
* **Rank-four Bell-diagonal closure, noisy CNOTs, and exact 4D Werner certificates.**
  Four Pauli coordinates (`src/bell_diagonal.py`) propagate the average
  unnormalized Bell state identically, including under bilateral two-qubit
  depolarizing CNOT gate noise (`experiments/round10_rank4_extensions.py`, verified
  against 45 four-qubit density-matrix combinations to `<= 4.44e-16`). Exact
  rational `k`-step contractive parallelepipeds (`results/round10_werner_cert/certify_werner.py`)
  certify rotation-controlled Werner persistence versus exponential depolarization
  at `(b=3, w=23/25)` and cyclic-Clifford persistence at `(b=6, w=9/10)`. Finite-depth
  numerical Werner threshold scans (`experiments/round9_rank4_audit.py` and
  `experiments/round10_rank4_extensions.py`, 20,000-layer bisection without early
  stopping plus 64-layer tail averages after `10,000` layers), noisy-CNOT depolarizing
  error tolerances (`1 - p_g^max`), and finite-depth rank-4 particle probes are
  explicitly distinguished from the exact rational certificates.

See `REPRODUCIBILITY.md` for the complete theorem-, table-, and figure-to-script
reproduction matrix.

## Figures and supporting derivations

LaTeX sources, plotted CSVs and vector PDFs are in `results/figures/`, with the
branch-number figure and its inputs in `results/quantum_upgrade_branching/`.
Selected proof notes are supplied as original supporting derivations. The
complete manuscript and third-party papers are not redistributed here.

Standard builders that need no manuscript checkout are:

```sh
python experiments/build_quantum_protocol_figure.py
python experiments/build_quantum_main_figures.py
python experiments/build_round7_mechanism_figure.py
python experiments/build_round8_quality_figure.py
```

Each supplied figure `.tex` can also be compiled with pdfLaTeX in its own
directory; the accompanying CSV inputs are included. One-use manuscript
integration and third-party paper-download/audit scripts are deliberately excluded.

## Interpretation, provenance and license

The work follows Wang et al., *A counter-intuitive low entanglement percolation
threshold in mixed-state quantum networks*, Communications Physics 9, 28 (2026),
DOI: [10.1038/s42005-025-02459-6](https://doi.org/10.1038/s42005-025-02459-6).
The original noninteger effective branching does not uniquely specify a
microscopic post-failure rule. Known precedents---including Yager's combination
rule, binary Fitch reconstruction, EKPS information contraction, full-distribution
propagation, and single-step noisy Bell-diagonal / multi-axis Clifford purification
maps---are attributed explicitly and not claimed as new.

This is the `v0.3.1` artifact. `artifact_manifest.json` lists SHA-256 hashes
and byte counts; `CITATION.cff` records the same version. Code uses the MIT
License; original numerical data and figure artwork use CC BY 4.0 (see
`DATA_LICENSE.md`).

Large-language-model assistance was used for literature checks, exploratory
derivations, code implementation, computational verification scripts, figure
preparation, and manuscript drafting and editing. All analytical proofs were
reviewed by the author, and independent implementations here are deterministic
computational checks rather than independent human peer review.
