"""Add CCC to the no-demeaning results so results_no_demean/ holds every estimator for the report.

CCC was not rerun: it always used the raw series, and the samples are the same. Its stored values are
copied from results/ (grids; realisation subsets of the narrow-grid run), and the noise and dt sweep
values come from the GPU runs (results/exp_noise_ccc.npz, exp_dt_ccc.npz). The sweeps' 0.1 value is the
narrow grid itself (stored CPU CCC; the GPU recomputation gives the same tau, see logs/no_demean_verify.log).

    python claude_tests/merge_no_demean.py
"""

import numpy as np

from lkif_rank_causal_bench.results import load_results, update_results

OLD, NEW = "results", "results_no_demean"
GRIDS = ["benchmark_ccc", "benchmark_ccc_long", "default_grid", "exp_stationary", "exp_outside_box"]
CCC_KEYS = ("ccc", "ccc_reverse", "ccc_per_realisation", "ccc_reverse_per_realisation", "ccc_sem", "ccc_reverse_sem")

for name in GRIDS:
    old, new = load_results(f"{OLD}/{name}.npz"), load_results(f"{NEW}/{name}.npz")
    assert np.array_equal(old["params_tensor"], new["params_tensor"]), name
    update_results(f"{NEW}/{name}.npz", {k: old[k] for k in CCC_KEYS if k in old})
    print(f"{name}: CCC copied ({', '.join(k for k in CCC_KEYS if k in old)})")

for sweep in ("noise", "dt"):
    gpu = np.load(f"{OLD}/exp_{sweep}_ccc.npz")
    labels = sorted({k.split("/")[0] for k in gpu.files if "/" in k and not k.startswith("0.1/")}, key=float)
    add = {}
    for lab in labels:
        for k in ("ccc", "ccc_reverse", "ccc_per_realisation", "ccc_reverse_per_realisation", "ccc_settings"):
            add[f"{lab}/{k}"] = gpu[f"{lab}/{k}"]
    add["ccc_windows"] = gpu["windows"]
    update_results(f"{NEW}/exp_{sweep}.npz", add)
    print(f"exp_{sweep}: GPU CCC added for {labels} (windows fixed in {gpu['windows']})")

d = load_results(f"{OLD}/default_grid.npz")
shape = d["truth"].shape
add = {"ccc_truth": d["truth"]}
for R in (10, 20, 40):
    add[f"{R}/ccc"] = d["ccc_per_realisation"][:, :R].mean(1).reshape(shape)
    add[f"{R}/ccc_reverse"] = d["ccc_reverse_per_realisation"][:, :R].mean(1).reshape(shape)
update_results(f"{NEW}/exp_realisations.npz", add)
print("exp_realisations: CCC subsets R = 10, 20, 40 from the narrow-grid run")
