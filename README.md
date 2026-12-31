# Beyond Self-Averaging

Research code and data for **Beyond Self-Averaging: Critical Behavior of
Mixed-State Entanglement Percolation under Stochastic Purification**, by Jiahao He.

This `v0.2.0` artifact extends the first research release. It is not an
accepted publication. Exact results concern declared instruments on independent,
resource-disjoint tree modules with ideal local operations and a jointly
operable target meganode. Remote halves used in bilateral purification must be
accessible within that common target. Separated boundary laboratories, shared
resources and finite-memory scheduling have different physical permissions.
The new verified results frozen here combine the upgrades in
`results/quantum_upgrade_*` and `results/round9_*` together with the
`quantum_recovery_reversal`, `branching_diagnostics`,
`quantum_landscape_reversal`, and `quantum_rank4_werner` figures, alongside
the earlier reproducible baseline. All 108 unit tests in `tests/` (including
`tests/test_bell_diagonal.py`) are included and verified in this release.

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

* **Bell-diagonal mean-state closure and Werner phase diagram.** Four Pauli
  coordinates (`src/bell_diagonal.py`) exactly propagate the average
  unnormalized Bell state for the specified independent-input instrument.
  Convexity of concurrence creates a strict zero-versus-positive separation
  between a strictly separable average output state (`F_bar = 905/2146 < 1/2`)
  and a strictly positive heralded entangled tail (`173/2025`, mean concurrence
  `13/225`). On Werner edges with per-layer bilateral Clifford rotations
  (`H x H`, DEJMPS `R_x(pi/2) x R_x(-pi/2)`, and cyclic `(S H) x (S^dag H)`),
  the exact 4D recursion exhibits discontinuous (first-order) onset and
  rotation-controlled branch-number ordering (`experiments/round9_rank4_audit.py`).
  Input rotations versus output relabeling and repeated binary DEJMPS are
  explicitly distinguished (`results/quantum_upgrade_rank4/notes.md`).
* **Three branches.** In the rank-two cone, `c*=49/75` separates extinction for
  every physical initial state at and below the boundary from persistence for
  every strictly positive initial mean above it. The local positive equilibrium
  has exact square-root amplitude `63281250/15647317` (`beta = 1/2`), verified
  in `experiments/verify_three_branch_upgrade.py` and
  `results/round9_global_landscape/compute_landscape.py`.
* **Double failure-rule reversal.** Exact rational Bernstein certificates prove
  a double asymptotic phase-boundary reversal across closed intervals:
  at `b=3`, on `[13/20, 49/75]` abort vanishes while sequential recovery
  persists (`inf_n m_n >= 1/3200`); at `b=6`, on `[267/500, 107/200]`
  (`[0.534, 0.535]`) sequential recovery vanishes from every physical initial
  state while available-input abort persists uniformly (`inf_n m_n >= 641601/10^11`,
  sharpened to `> 3/100` at `c=267/500`). See
  `results/round9_reversal/certify_reversal.py` and
  `results/quantum_upgrade_recovery/`.
* **Branching landscape, deterministic tails, and short-cycle check.** Exact
  certificates separate `b=5` and `b=6` across `[0.54, 0.555]`. Across `b=2..40`,
  `results/round9_global_landscape/compute_landscape.py` and
  `results/quantum_upgrade_branching/` compare abort, active random thinning
  (`theta < 1`), sequential recovery, odd-`b` majority voting, effective-branch
  thresholds, EKPS (`1/sqrt(b)`), and matched leaf-resource budgets.
  `results/round9_deterministic_tails/deterministic_solver.py` provides an
  `O(b M^2)` moment-preserving deterministic 1D transfer-operator check
  (moment error `<= 7.2e-16`) and an exact rational 4-cycle sensitivity audit.

Absent inputs differ from present pairs of zero concurrence. Available-input
abort skips absence and discards a module on its first purification rejection.
Sequential recovery retains untouched inputs and consumes each original input
at most once; it generates no new pair after rejection. Different failure
handling defines a different model.

## Reproduce the principal results

Run from the repository root. Certificate scripts write JSON beside their source;
saved outputs are included for comparison. Read the notes before interpreting
numerical trajectories as asymptotic evidence.

| Result | Command or artifact |
| --- | --- |
| Original effective-branch thresholds | `python experiments/reproduce_self_averaging.py` |
| Small-tree exact and stochastic checks | `python experiments/validate_stochastic_tree.py` |
| Three-branch global extinction | `python results/round3_theory/critical_global_certificate.py` |
| Three-branch persistence | `python results/round4_positive/persistence_checks.py` |
| Continuous onset bound | `python results/round4_positive/continuous_onset_checks.py` |
| All-positive-state capture and local equilibrium expansion | `python experiments/verify_three_branch_upgrade.py` |
| Five/six-branch extinction | `python results/round5_b56_bounds/extinction_checks.py` |
| Five/six-branch persistence | `python results/round5_b56_bounds/persistence_checks.py` |
| Separate persistence-coefficient reconstruction | `python results/round5_b56_bounds/review_persistence.py` |
| Same-instrument conditional-mean compression | `python results/round5_matched_protocol/run_matched_comparison.py` |
| Availability-feedback certificates | `python results/round7_mechanism/independent_review_checks.py` |
| Rank-two quantum instrument | `python experiments/round7_density_audit.py` |
| Rank-four mean-state and independent quantum circuits | `python experiments/verify_bell_diagonal_closure.py` |
| Rank-four Werner phase diagram, Clifford rotations & convexity separation | `python experiments/round9_rank4_audit.py` |
| Double failure-rule interval reversal (`b=3` and `b=6`) | `python results/round9_reversal/certify_reversal.py` |
| Global branching landscape, thinning, resource budgets & `b=3` upgrades | `python results/round9_global_landscape/compute_landscape.py` |
| Deterministic moment-preserving 1D tail solver & 4-cycle sensitivity | `python results/round9_deterministic_tails/deterministic_solver.py` |
| Recovery global extinction at `c=267/500` | `python results/quantum_upgrade_recovery/recovery_extinction_certificate.py` |
| Abort persistence at `b=6,c=267/500` | `python results/quantum_upgrade_recovery/abort_persistence_certificate.py` |
| Separate recovery-certificate check | `python results/quantum_upgrade_recovery/bounded_review.py` |
| Counterexample to naive FOSD iteration | `python results/quantum_upgrade_recovery/ordering_counterexample.py` |
| Fidelity boundaries | `python results/round8_quality_theory/quality_boundary_checks.py` |
| Finite-depth endpoint bounds | `python results/round8_quality_theory/finite_depth_endpoint_checks.py` |
| Separate endpoint enumeration | `python results/round8_quality_theory/finite_depth_endpoint_independent_review.py` |
| Original finite-depth failure-rule comparison | `python results/round8_failure_rules/run_failure_rule_audit.py` |
| Directed finite-depth reversal certificate | `python results/round8_failure_rules/finite_depth_interval_order.py` |
| Higher-branch finite-window diagnostics | `python results/quantum_upgrade_branching/audit_branching.py` |
| Higher-precision/classical-reference checks | `python results/quantum_upgrade_branching/mp_and_classical_checks.py` |
| Quality-population data | `results/round8_quality_convergence/main/` |

The full population experiment is regenerated with
`python experiments/round8_quality_convergence.py --workers 4`; it takes much
longer than the unit tests. Large-branch and rank-four exploratory scripts can
also be expensive and do not replace proof certificates. A deterministic grid
removes Monte Carlo noise but does not itself certify discretization error or
stochastic-dominance bounds. A zero sampled tail does not prove exact probability
zero, and between-run intervals do not certify finite-population bias.

## Figures and supporting derivations

LaTeX sources, plotted CSVs and vector PDFs are in `results/figures/`, with the
branch-number figure and its inputs in `results/quantum_upgrade_branching/`.
Selected proof notes are supplied as original supporting derivations. The
complete manuscript and third-party papers are not redistributed.

Standard builders that need no manuscript checkout are:

```sh
python experiments/build_quantum_protocol_figure.py
python experiments/build_quantum_main_figures.py
python experiments/build_round7_mechanism_figure.py
python experiments/build_round8_quality_figure.py
```

Each supplied figure `.tex` can also be compiled with pdfLaTeX in its own
directory; the accompanying CSV inputs are included. The recovery and round-nine
figure builders additionally mirror PDFs to a separate manuscript checkout, so
that final mirror stage expects `manuscript/figures/`. In this code-only artifact,
use the supplied standalone `.tex` for those figures. No formal manuscript source
is needed to render them. One-use manuscript integration and third-party
paper-download/audit scripts are deliberately excluded.

## Interpretation, provenance and license

The work follows Wang et al., *A counter-intuitive low entanglement percolation
threshold in mixed-state quantum networks*, Communications Physics 9, 28 (2026),
DOI: [10.1038/s42005-025-02459-6](https://doi.org/10.1038/s42005-025-02459-6).
The original noninteger effective branching does not uniquely specify a
microscopic post-failure rule. The current instruments are declared explicitly.
The known Fitch/Yager local kernel, distribution propagation, weighted
reconstruction framework and local linearization are not claimed as new.

This is the `v0.2.0` artifact. `artifact_manifest.json` lists SHA-256 hashes
and byte counts; `CITATION.cff` records the same version. The repository URL
identifies the project, and this local export does not imply a public tag has
been created. No archival DOI is claimed. Code uses the MIT License; original
numerical data and figure artwork use CC BY 4.0 (see `DATA_LICENSE.md`).

Large-language-model assistance was used for literature work, mathematical
exploration, implementation, computational checking, figure preparation and
writing. Independent implementations here are computational checks, not
independent human peer review. The repository does not imply final author
approval of a manuscript.
