# claude_tests

Diagnostic scripts that produced the numbers behind design decisions in this
repo, plus the logged output of each run.

These are **investigations**, not assertions: they print numbers for a human to
read. Permanent checks live in `tests/` as pytest cases. Where one of these
established something worth defending, the pytest case that now guards it is
named below.

```
python claude_tests/run.py                   # run everything, log everything
python claude_tests/run.py --cheap           # just the fast ones
python claude_tests/run.py ccc_window        # substring match
python claude_tests/run.py --list
```

`run.py` writes `logs/<script>.log` with a header recording the timestamp, git
commit, duration and exit status, keeping the previous log as `.log.prev`. Each
child runs under a 4 GB `ulimit -v`, because an unbounded JAX job here once
took the editor down with it.

## LKIF / ground truth

| script | question | finding | guarded by |
|---|---|---|---|
| `lkif_symbolic_vs_ode.py` | Does the diffrax moment-ODE route agree with the sympy matrix-exponential route? | Yes, to 1.1e-16. This is what licensed deleting the symbolic pipeline. 30.7 s to lambdify + evaluate all 16 symbolic entries at one point. | `test_tc.py::test_raw_flow_matches_symbolic` (`-m slow`) |
| `symbolic_lambdify_cost.py` | Why is the symbolic path unusable? | Entries (0,1) and (1,0) are 2.4–2.7 **million** characters. Lambdify alone is fast with `cse`; the cost is downstream in jit/vmap. | — |
| `lkif_structure_probe.py` | Which matrix entries carry signal? | Only column 1. Columns 0, 2, 3 have one contributing term each and integrate to exactly the window length (1.0 after averaging). `TRUTH_ENTRY = (2,1)`. | `test_lkif.py::test_position_columns_always_saturate` |
| `lkif_parameter_trends.py` | How does the truth move with the parameters? | Rises with μ (saturating), falls with β. At K=1 with equal initial variances the driver block is degenerate (Σ₃₄ ≡ 0). | `test_lkif.py::test_truth_trend_in_mu_is_increasing`, `..._beta_is_decreasing` |
| `lkif_raw_flow_growth.py` | Does the unnormalised flow stay bounded over the window? | Yes here (~0.29–0.43 over τ∈[0,60]) even though Σ₁₁ grows to 26. The raw integral was not the solver failure. | — |
| `q_rank_and_column_saturation.py` | Is `Q` rank-2, and do columns 0/2/3 always saturate? | `Q` is **rank 4**: velocity noise diffuses into position, `Q[0,0] = 3.2048e-05` vs predicted `q1·dt³/3 = 3.3333e-05`. Columns 0 and 2 always saturate; column 3 only when `beta2 = 0` **and** `G = 0`. | `test_sampling.py::test_Q_is_full_rank_not_velocity_only`, `test_lkif.py::test_driver_column_saturates_only_in_the_free_case` |

## Solver

| script | question | finding | guarded by |
|---|---|---|---|
| `solver_pointwise_scan.py` | Which grid points blow the step budget? | **None** point-by-point at `max_steps=100k`. Ruled out a per-point stiffness problem and pointed at precision instead. | — |
| `solver_grid_steps.py` | Does the vmapped grid solve need a bigger budget? | No — it completes in 2.0 s at 100k steps in float64. The real cause of the failed run was float32: `atol=1e-9` is below float32 eps (~1.2e-7), so the controller shrinks the step forever. `jax_enable_x64` was only set inside the lazily-imported CCC modules. | `test_lkif.py::test_grid_rejects_float32_tolerances` |

## Sampler

| script | question | finding | guarded by |
|---|---|---|---|
| `sampler_autocorrelation.py` | Do the sampled series have the right lag structure? | The original sampler: raw lag-1 autocorrelation ≈0.95 (all of it from the deterministic mean) but the **fluctuation** about the mean ≈0.02, i.e. white noise. It was drawing an independent Gaussian per time point, so no GC/TE/CCC value computed on it meant anything. | `test_sampling.py::test_trajectory_satisfies_propagator_exactly`, `..._fluctuation_is_autocorrelated` |

## CCC

| script | question | finding | guarded by |
|---|---|---|---|
| `ccc_matlab_regression.py` | Do my edits to ETC change any result? | **No — `max abs diff: 0.0`** against the stored MATLAB-matched sweep. This is what licensed removing the `-1` sentinel and the per-call debug callbacks. | `test_ccc.py::test_matches_matlab_reference` |
| `ccc_vmap_and_sentinel.py` | Does `CCC_calculation` survive `vmap`, and what does a `-1.0` datum do? | vmap is fine. Identical values for scaled inputs is correct (binning is per-window min/max, so CCC is scale-invariant). | `test_ccc.py::test_ccc_is_scale_invariant` |
| `ccc_window_sweep.py` | Which (past, present, jump, bins) resolve direction? | `(90,90,90,16)` — what `experiments/ccc_vs_tc.py` used — is the **worst**: forward 0.0384 vs reverse 0.0273, almost no separation. CCC needs `present ≪ past`. Best: `(150,15,40,8)` / `(200,20,50,8)`. | `test_ccc.py::test_check_flags_equal_past_and_present` |
| `ccc_coupling_monotonicity.py` | Does CCC rank the coupling? | Yes, averaged over realisations: Kendall τ = **+1.0** along μ at `(150,15,40,8)` and `(200,20,50,8)`, forward/|reverse| up to 6.0. Single realisations are too noisy; the averaging is what matters. | `test_ccc.py::test_ccc_increases_with_coupling` |
| `ccc_cpu_timing.py` | What does CCC cost on CPU? | ~169 ms per call warm at `past+present=220`, roughly flat in chunk size above 32. Cost scales ≈ (past+present)² per window. | — |
| `ccc_grid_breakdown.py` | Why is CCC's grid-wide score weak? | Not noise: per-realisation sd 0.0118 vs grid signal spread 0.0430, so 10-realisation sem is <9% of the signal. The failure is structural and concentrated at small K — worst reverse false positive **+0.2845** at K=0.40. | — |
| `ccc_periods_per_window.py` | What governs CCC's accuracy? | Within one run, frac(forward>reverse) rises 0.00 / 0.28 / 0.64 / 0.72 / 0.84 with K. **The periods-per-window reading of this was wrong** — see the next row. | — |
| `ccc_window_length_comparison.py` | Does a longer `ccc_past` fix CCC? | **No.** Two runs with 1.3 vs 4.1 driver periods at K_min give the same damage profile by K (1.00/0.72/0.36/0.28/0.16 vs 1.00/0.68/0.40/0.28/0.20) and the same global τ (+0.330 vs +0.335). The failure is governed by **K and μ**, not window length: at K=0.4 CCC mis-ranks the direction at 100% of points even with 4.08 periods in the window. Window length does set magnitude and sign — median forward −0.0009 → +0.0073, separation −0.1× → 7.4×. CCC's ranking is also not realisation-noise-limited (sem/signal ≈ 0.10). | `test_ccc.py::test_check_flags_small_K_for_ccc`, `..._weak_coupling_for_ccc`, `..._too_short_ccc_window` |

## Note on two scripts that had rotted

`lkif_structure_probe.py` and `lkif_parameter_trends.py` were written before
`_integrate_single` gained its `G` and `beta2` parameters, and were still
calling it positionally — so `G` was receiving `1e-8` and the scripts died in
`jnp.diagonal`. They were fixed when first run under `run.py`. Keeping these in
the repo with logs is what surfaced it; in a scratchpad they would simply have
been discarded.

## Experiments for the results report (Nov 2026)

These ran as `exp_*.py` scripts driven by `queue_*.sh`. After the refactor,
each one is a YAML file in `configs/`, run with
`python -m lkif_rank_causal_bench run configs/<name>.yaml`. The scripts were
removed; their logs stay in `logs/` as the record of the original runs.

| config (was) | question | finding |
|---|---|---|
| `default_grid.yaml` (`exp_default_grid_gc/_ccc/_te`, `exp_other_estimators`) | Default grid (6×6×6, K ≥ 1, μ ≥ 0.5, R = 40): all estimators | τ: GC +0.31, CCC +0.39, TE −0.02, PCMCI +0.13, CCM +0.33. The truth spans only 0.41–0.52. |
| `lag_order.yaml` (`exp_gc_lag_statespace`) | GC lag order 1–8, and exact GC from the model (Kalman filter) | The lag-2 estimate is 21× the exact GC. τ rises from +0.13 (lag 1) to +0.51 (lag 8); exact GC +0.35. |
| `noise_sweep.yaml`, `dt_sweep.yaml`, `realisations.yaml` (`exp_noise`, `exp_dt`, `exp_realisations`) | Sensitivity to q, Δt, R | GC τ goes from −0.17 to +0.62 (q 0.01 → 1) and from +0.24 to +0.58 (Δt 0.05 → 0.4). GC and CCC are converged by R = 10. |
| `stationary.yaml`, `outside_box.yaml` (`exp_stationary`, `exp_outside_box`, `exp_extra_ccc`, `exp_setups_other`) | Stationary route; grid outside the CCC box | Outside the box: bivariate GC +0.90, CCM +0.83, CCC −0.42 with the wrong direction everywhere. |
| `wide_long.yaml`, `wide_short.yaml` (`exp_wide_grid_te` plus the original runs) | Wide 5×5×5 grids | GC +0.63/+0.67, TE +0.33/+0.39, PCMCI +0.40/+0.37, CCM +0.61/+0.59 (long/short). |
| `false_positives.yaml`, `false_positives_te.yaml` (`exp_false_positives*`) | Significance in the null direction | False positives: GC 2–6 %, CCC 7 %, TE trial-shuffle 93 %, so that test is invalid for Kraskov TE. |
| `bootstrap.yaml`, `bootstrap_te.yaml` (`exp_bootstrap*`) | Confidence intervals for τ | GC [+0.303, +0.308]; CCC [+0.385, +0.397]. TE uses subsets without replacement: [−0.061, −0.052] at R = 20. |

## Refactor checks (Nov 2026)

| script | question | finding |
|---|---|---|
| `batch_size_bitwise.py` | Is one point bitwise the same whatever the vmap batch size? | CCC: yes. GC: no, it differs at 1e-16, so GC is checked inside its original 4-point chunk. |
| `refactor_equivalence.py` | Does `lkif_rank_causal_bench` reproduce the stored results bit for bit? | Yes, all 33 checks: samples and truth over the whole grid; GC/TE/CCC at two points with R = 10; PCMCI/CCM; exact GC; bootstrap generator order; the report JSON. JAX results also depend on XLA threading (single-threaded XLA moves samples by ~2e-6), so the check must run in a normal process. |
| `false_positive_rank_rule.py` | Surrogate p-values with 19 surrogates | The smallest attainable p is 0.05, so the rule is p ≤ α (the scripts used p < α at first). |
| `sampler_block_equivalence.py` | Does block sampling change trajectories? | No: the maximum difference is 3e-14, rounding only. |
| `ccc_cpu_timing_long.py` | CCC cost at 640/64/200/8 | Compile 1.7 s; 1.12 s per call with default threads, 0.82 s pinned to one thread. |

`logs/crash_2026-11-23.md` records the laptop reset during the first attempt at these runs.

- `report_add_equations.py` — one-off: replaced prose in docs/Results_Report.docx with Office Math equations (by paragraph id; needs `pypandoc-binary`, since removed). Pre-edit copy: docs/Results_Report.before_equations.docx.
- `pcmci_significance_from_stored.py` — PCMCI detection and false-positive rates from the stored p-values on all five grids, raw and Bonferroni ×2 (log in `logs/`). Default grid: 77.8 % / 5.1 % corrected.
- `remote_pcmci_bootstrap.py` — standalone PCMCI bootstrap (numpy, scipy, tigramite only) for a many-core server; same draws as `configs/bootstrap_pcmci.yaml`, `--check` reproduces stored values. Bundle: `results/remote_pcmci_bundle.tar.gz`.
- `remote_pcmci_import.py` — turns the server's raw output into `results/exp_bootstrap_pcmci.npz`, re-checking two fits locally.
- `report_add_significance.py` — one-off: added the PCMCI/CCM significance text, the CCM interval and the new Figures 16-17 to docs/Results_Report.docx. Pre-edit copy: docs/Results_Report.before_significance.docx.
- Runs: `configs/false_positives_ccm.yaml` (log `logs/false_positives_ccm.log`, 16.8 min): CCM surrogates significant at 100 % both ways; paired t-test forward 28 %, reverse 64 %. `configs/bootstrap_ccm.yaml` (log `logs/bootstrap_ccm.log`): global τ +0.331 [+0.300, +0.339].
- PCMCI bootstrap run on the 112-core server (110 workers, 545 s; raw output `results/pcmci_bootstrap_raw.npz`), imported with `remote_pcmci_import.py` (log `logs/remote_pcmci_import.log`; two fits re-checked locally, identical): global τ +0.129 [+0.083, +0.175], B = 50.
- `report_add_pcmci_ci.py` — one-off: added the PCMCI interval to Figure 17 and Section 8 of docs/Results_Report.docx. Pre-edit copy: docs/Results_Report.before_pcmci_ci.docx.
- `report_feedback_extract.py` — lists the reviewer's red-font comments and red-shaded (e6b8af) text in docs/Results_Report.docx with paraIds. Logs: `logs/report_feedback_extract.log`, full text in `logs/report_feedback_fulltext.md`.
- `demean_effect_gc.py` — GC (lag 2) on the default grid with and without ensemble demeaning (log `logs/demean_effect_gc.log`). Ensemble mean is ~0.85 × the across-realisation spread (rms); conditional GC τ +0.306 demeaned vs +0.320 raw, raw GC 1.09× larger (median); bivariate −0.04 vs −0.09; no direction errors either way. Demeaning was introduced in commit 01da75e (not in the pre-Claude code).
- `report_feedback_figures.py` — redraws only overview, overview_axes and significance figures from stored results (grid label "Default" → "Narrow"; significance figure grouped by test, untested cases marked "not run").
- `report_apply_feedback.py` — one-off: rebuilt docs/Results_Report.docx per the supervisor's red comments (discovery order wide → CCC settings → narrow → all grids; plain-language estimator definitions; demeaning stated truthfully incl. CCC on raw data; closed-form GC in one equation; trial-shuffle as the common test with gaps stated; red comments removed; A matrix and two √ equations regenerated after the Google Docs export broke them). Pre-edit copy: docs/Results_Report.before_feedback.docx. Render: `logs/report_apply_feedback_render.pdf`.
- No-demeaning rerun (CCC not rerun): `demean` switch added to GC, TE, PCMCI, CCM (default true reproduces stored values; `check_demean_switch.py`, log `logs/check_demean_switch.log`), TE `workers` option (parallel over points, identical values). Configs in `configs/no_demean/` write to `results_no_demean/`. `check_same_samples.py` (+ `same_samples_reference.npz`) verifies the regenerated samples are those the stored runs and their CCC used (log `logs/check_same_samples_local.log`: all match ≤ 1.6e-15; first 40 of 80 seed-0 realisations = the narrow-grid draw). Bundle for the server: `lkif_bench.tar.gz` in the repo root (tested in a fresh pip venv: smoke run and sample check pass).
- Server sample check: stationary grid MISMATCH (GC rel diff 7.1e-4; other grids 1e-12) with matching package versions; no near-equal eigenvalues (`stationary_eig_gaps.py`, log `logs/stationary_eig_gaps.log`), so likely eigenvector sign choice in the server's LAPACK when drawing the stationary initial state. Fix: grid option `samples_from`; `configs/no_demean/stationary.yaml` loads `results/exp_stationary_samples.npy` (shipped in the bundle, now ~194 MB). `check_samples_from.py` (log `logs/check_samples_from.log`): all 216 stored GC values reproduced exactly from the loaded file.
- `ccc_gpu/` — standalone GPU CCC for the noise and dt sweeps (numpy + jax only; CCC code copied unchanged; sampler copied from the package, bit-identical: `ccc_gpu_same_as_package.py`, log `logs/ccc_gpu_same_as_package.log`). `check` on CPU here: sampler = stored samples exactly (float32), CCC = stored exactly (log `logs/ccc_gpu_standalone_check_cpu.log`); smoke log `logs/ccc_gpu_standalone_smoke_cpu.log`. Bundle: `ccc_gpu.tar.gz` in the repo root (replaces the earlier package-dependent `lkif_ccc_gpu.tar.gz`).
- GPU check on the server (8 × H100): CCC 1.6–1.8 ms per item at batch ≥ 1024 on one GPU (CPU here ~1.8 s per item); sampler vs stored samples 4.8e-7 in float32 (rounding of ~1e-12 differences); GPU CCC on the stored samples differs from stored CPU CCC for 38/320 forward items (max 3.2e-3) and 16/320 reverse (max 7.8e-4). Added the 0.1 value to both GPU sweeps (narrow grid recomputed on GPU) so each sweep is from one device and the GPU–CPU effect can be measured on the full grid; `ccc_gpu.tar.gz` repacked.
- Server results back: CPU job in `results_no_demean/` (unpacked from `results_no_demean.tar.gz`), GPU CCC in `results/exp_noise_ccc.npz`, `results/exp_dt_ccc.npz`. `no_demean_verify.py` (log `logs/no_demean_verify.log`): same systems; GPU samples = package samples except dt 0.2 point 213, where the server CPU job differs from local at the same single point (`dt02_points.py`, log `logs/dt02_points.log`), so both server jobs share samples; GPU vs CPU CCC on the narrow grid: 14.8 % of per-realisation values differ (max 5.6e-3), point means ≤ 2.1e-4 (median SEM 2.8e-3), tau and direction errors identical (+0.391, 16.2 %). Old vs new tau per estimator and sweeps: `no_demean_sweeps.py` (log `logs/no_demean_sweeps.log`).
- Report on the no-demeaning results: `merge_no_demean.py` (log `logs/merge_no_demean.log`) adds CCC to `results_no_demean/` (grids and realisation subsets from the stored CPU runs, sweep values from the GPU runs; untouched server copy in `results_no_demean_server_copy/`). Figures and `docs/report_numbers.json` from `python -m lkif_rank_causal_bench figures|numbers --results results_no_demean` (sensitivity figure now shows all five estimators; significance and confidence figures and numbers removed from the report pipeline). Numbers used: `logs/report_no_demean_numbers.log`. `report_no_demean.py` rebuilds docs/Results_Report.docx from the pre-feedback copy (log `logs/report_no_demean.log`, render `logs/report_no_demean_render.pdf`); previous version kept as docs/Results_Report.before_no_demean.docx.
