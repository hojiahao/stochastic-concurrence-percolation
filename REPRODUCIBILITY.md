# Reproducibility Map (`v0.3.1`)

This index maps every theorem, proposition, table, and figure in **Beyond Self-Averaging: Critical Behavior of Mixed-State Entanglement Percolation under Stochastic Purification** to the exact script, data artifact, and unit test that verifies it. All commands run from the repository root.

## Quick Verification

```sh
python -m pytest tests -q
```

Expected result: **114 passed** (covers exact rank-2 & rank-4 closures, density-operator audits, noisy CNOT closure, exact rational Bernstein & interval-box certificates, and provenance consistency).

## Theorem / Proposition Map

| Manuscript statement | Scope / evidence tier | Verification command | Saved artifact |
| --- | --- | --- | --- |
| **Theorem 1** ($b=3$ global boundary at $c_*=49/75$ & continuous onset) | Exact rational Bernstein certificates + analytic proof | `python results/round3_theory/critical_global_certificate.py`<br>`python results/round4_positive/persistence_checks.py`<br>`python results/round4_positive/continuous_onset_checks.py`<br>`python experiments/verify_three_branch_upgrade.py` | `results/round3_theory/critical_global_certificate.json`<br>`results/round4_positive/persistence_certificate.json`<br>`results/round4_positive/continuous_onset_certificate.json` |
| **Proposition 2** ($b=3$ local square-root equilibrium branch $\beta=1/2$) | Exact symbolic / rational SymPy verification | `python results/round9_global_landscape/compute_landscape.py` | `results/round9_global_landscape/b3_global_upgrade.json` |
| **Theorem 3** ($b=5$ vs. $b=6$ separation on $[27/50, 111/200]$) | Exact rational Bernstein certificates | `python results/round5_b56_bounds/extinction_checks.py`<br>`python results/round5_b56_bounds/persistence_checks.py`<br>`python results/round5_b56_bounds/review_persistence.py` | `results/round5_b56_bounds/extinction_b5_certificate.json`<br>`results/round5_b56_bounds/persistence_certificate.json` |
| **Proposition 4 & Corollary 5** (Local availability cycle stability) | Analytic proof + rational interval certificates | `python results/round7_mechanism/independent_review_checks.py` | `results/round7_mechanism/mechanism_certificate.json` |
| **Proposition 6** (All-branch extinction for $bc^2 \le 1$) | Self-contained analytic proof (Appendix A.1) | See Appendix A.1 (`results/round3_theory/GLOBAL_BOUNDARY_ZH.md`) | Analytic proof |
| **Theorem 7** (Certified double failure-rule reversal on $[13/20, 49/75]$ & $[267/500, 107/200]$) | Exact rational Bernstein + directed interval-box certificates | `python results/round9_reversal/certify_reversal.py`<br>`python results/quantum_upgrade_recovery/abort_persistence_certificate.py`<br>`python results/quantum_upgrade_recovery/bounded_review.py` | `results/round9_reversal/reversal_certificates.json`<br>`results/quantum_upgrade_recovery/abort_persistence_certificate.json` |
| **Theorem 8 & Eqs. (27)--(28)** (Strict fidelity boundaries & $N\ge 6$ endpoint upper bounds) | Analytic proof + directed rational brackets | `python results/round8_quality_theory/quality_boundary_checks.py`<br>`python results/round8_quality_theory/finite_depth_endpoint_checks.py`<br>`python results/round8_quality_theory/finite_depth_endpoint_independent_review.py` | `results/round8_quality_theory/quality_boundaries.csv`<br>`results/round8_quality_theory/finite_depth_endpoint_certificate.json` |
| **Proposition 9 & Eq. (31)** (Exact 4D Bell-diagonal closure & depolarizing CNOT closure) | Analytic proof + 4/6-qubit density-operator audits | `python experiments/verify_bell_diagonal_closure.py`<br>`python experiments/round9_rank4_audit.py`<br>`python experiments/round10_rank4_extensions.py` | `results/round9_rank4/audit.json`<br>`results/round10_rank4_ext/summary.json` |
| **Theorem 10** (Certified 4D Werner persistence & rotation separation at $(3, 23/25)$ and $(6, 9/10)$) | Exact `Fraction` $k$-step contractive parallelepipeds (grid $10^{140}$) | `python results/round10_werner_cert/certify_werner.py` | `results/round10_werner_cert/werner_4d_certificates.json` |

## Figure & Numerical Data Map

| Manuscript figure / table | Generation script | Source data |
| --- | --- | --- |
| **Fig. 1** (`quantum_protocol.pdf`) | `experiments/build_quantum_protocol_figure.py` | Vector TikZ diagram |
| **Fig. 2** (`quantum_global_results.pdf`) | `experiments/build_quantum_main_figures.py` | `src/stochastic_tree.py` + Round 3–5 certificates |
| **Fig. 3** (`round7_mechanism.pdf`) | `experiments/build_round7_mechanism_figure.py` | `results/round7_mechanism/mechanism_certificate.json`, `results/round7_cross_background/local_probes.csv` |
| **Fig. 4** (`quantum_landscape_reversal.pdf`) | `experiments/build_round9_figures.py` | `results/round9_global_landscape/branch_landscape.csv` ($q_0=1$, unified $32{,}768$-step window), `results/round9_reversal/reversal_certificates.json` |
| **Fig. 5** (`quantum_recovery_reversal.pdf`) | `experiments/build_quantum_recovery_figure.py` | 80-digit mpmath trajectories + Round 9 / upgrade recovery certificates |
| **Fig. 6** (`quantum_quality_boundaries.pdf`) | `experiments/build_quantum_main_figures.py` | `results/round8_quality_theory/quality_boundaries.csv`, `finite_depth_endpoint_certificate.json` |
| **Fig. 7** (`quantum_rank4_werner.pdf`) | `experiments/build_round9_figures.py` | `results/round9_rank4/werner_thresholds.csv` ($20{,}000$-layer bisection, no early break), `werner_curves.csv` (64-layer tail window after $10^4$ layers, no early break), `results/round10_rank4_ext/repeated_dejmps_werner.csv` ($20{,}000$-layer bisection, no early break) |
| **Fig. 8** (`round8_quality_convergence.pdf`) | `experiments/build_round8_quality_figure.py` | `results/round8_quality_convergence/main/summary.csv` & `runs.csv` |
| **Fig. 9** (`branching_diagnostics.pdf`) | `results/quantum_upgrade_branching/build_branching_figure.py` | `results/quantum_upgrade_branching/` |
| **Deterministic 1D tails & correlated-error check** (Sec. 9) | `results/round9_deterministic_tails/deterministic_solver.py` | `results/round9_deterministic_tails/deterministic_tails.csv`, `cycle_sensitivity.csv` |
| **Noisy CNOT gate tolerance & Hadamard $b=6$ finite-depth probe** (Sec. 8 & App. I) | `experiments/round10_rank4_extensions.py` | `results/round10_rank4_ext/noisy_gate_tolerance.csv`, `hadamard_b6_resonant_probe.csv` |
