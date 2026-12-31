# Beyond Self-Averaging

Research code and data for **Beyond Self-Averaging: Critical Behavior of
Mixed-State Entanglement Percolation under Stochastic Purification**, by Jiahao He.

This is a working research artifact, not an accepted publication. It studies
independent tree modules of rank-two Bell-diagonal pairs. Absent inputs are
skipped and the first purification rejection aborts the selected module.
Different failure handling defines a different model.

## Install and test

Python 3.10 or newer is recommended. From the repository root:

```sh
python -m venv .venv
# Activate the environment using your shell's activation command.
python -m pip install -r requirements.txt
python -m pytest tests -q
```

`requirements.txt` records versions from the validation environment; scripts use
NumPy, SciPy, SymPy and mpmath. Plot building additionally uses pypdf, Pillow,
pdfLaTeX, TikZ/PGFPlots, and Poppler command-line utilities. Figure PDFs contain
vector artwork; raster previews are not inputs to the manuscript figures.

## Reproduce the principal results

Run commands from the repository root. Certificate scripts write their JSON
outputs beside their source; saved outputs are included for comparison.

| Result | Command or artifact |
| --- | --- |
| Original effective-branch thresholds | `python experiments/reproduce_self_averaging.py` |
| Small-tree exact and stochastic checks | `python experiments/validate_stochastic_tree.py` |
| Three-branch extinction certificate | `python results/round3_theory/critical_global_certificate.py` |
| Three-branch persistence | `python results/round4_positive/persistence_checks.py` |
| Continuous onset bound | `python results/round4_positive/continuous_onset_checks.py` |
| Five/six-branch extinction | `python results/round5_b56_bounds/extinction_checks.py` |
| Five/six-branch persistence | `python results/round5_b56_bounds/persistence_checks.py` |
| Separate reconstruction of persistence coefficients | `python results/round5_b56_bounds/review_persistence.py` |
| Same-instrument conditional-mean compression | `python results/round5_matched_protocol/run_matched_comparison.py` |
| Availability-feedback certificates | `python results/round7_mechanism/independent_review_checks.py` |
| Explicit quantum-instrument calculation | `python experiments/round7_density_audit.py` |
| Fidelity boundaries | `python results/round8_quality_theory/quality_boundary_checks.py` |
| Finite-depth endpoint bounds | `python results/round8_quality_theory/finite_depth_endpoint_checks.py` |
| Separate endpoint position-enumeration check | `python results/round8_quality_theory/finite_depth_endpoint_independent_review.py` |
| Failure-rule comparison | `python results/round8_failure_rules/run_failure_rule_audit.py` |
| Directed finite-depth reversal certificate | `python results/round8_failure_rules/finite_depth_interval_order.py` |
| Quality-population data | `results/round8_quality_convergence/main/` |

The full population experiment can be regenerated using
`python experiments/round8_quality_convergence.py --workers 4`. It comprises
six cases, three population sizes and eight independent runs, to depth 512.
The stored CSV files include the individual-run summaries and shallow exact
checks. This command takes substantially longer than the unit tests.

## Manuscript figures

LaTeX sources, plotted data and vector PDFs are in `results/figures/`.

```sh
python experiments/build_quantum_protocol_figure.py
python experiments/build_quantum_main_figures.py
python experiments/build_round7_mechanism_figure.py
python experiments/build_round8_quality_figure.py
```

These require a working TeX installation with the packages listed above. The
five manuscript figures are `quantum_protocol`, `quantum_global_results`,
`round7_mechanism`, `quantum_quality_boundaries`, and
`round8_quality_convergence`. The complete manuscript is maintained separately;
third-party paper PDFs and local editorial notes are not redistributed here.

## Interpretation

* The three-branch global boundary is 49/75. Extinction covers every physical
  initial state; persistence above it is proved for a perfect boundary.
* The five/six-branch separation on [0.54, 0.555] is protocol-specific and changes
  total tree resources. It is not a throughput comparison or a full degree phase
  diagram.
* A zero observed tail is not a proof that the exact probability is zero.
  Between-run intervals do not certify finite-population bias.
* Script-to-script checks and independent implementations here are computational
  checks, not a claim of independent human peer review.

The work follows Wang et al., *A counter-intuitive low entanglement percolation
threshold in mixed-state quantum networks*, Communications Physics 9, 28 (2026),
DOI: [10.1038/s42005-025-02459-6](https://doi.org/10.1038/s42005-025-02459-6).
The original paper's noninteger effective branching does not uniquely specify
a microscopic post-failure rule. Our protocol is declared explicitly.

## Version, provenance and license

The `v0.1.0` tag identifies the first public research artifact. The file
`artifact_manifest.json` lists SHA-256 hashes of the supplied code and data.
`CITATION.cff` contains author and repository metadata. No archival DOI is
claimed. Source code is released under the MIT License; original numerical
datasets and original figure artwork under CC BY 4.0 (see `DATA_LICENSE.md`).

Large-language-model assistance was used for literature work, mathematical
exploration, implementation, computational checking, figure preparation and
writing. The repository does not imply final author approval of a manuscript.
