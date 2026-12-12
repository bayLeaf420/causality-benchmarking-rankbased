"""Sweeps without demeaning: Kendall tau per value for every estimator (CPU job) and CCC (GPU), next to the old demeaned values.

python claude_tests/no_demean_sweeps.py
"""

import numpy as np

from lkif_rank_causal_bench.analysis.agreement import kendall
from lkif_rank_causal_bench.results import load_results

KEYS = ["gc_conditional", "gc_bivariate", "te_conditional", "te_bivariate", "pcmci", "ccm"]
narrow_new, narrow_old = load_results("results_no_demean/default_grid.npz"), load_results("results/default_grid.npz")
for sweep, fname, gpu in (("noise", "exp_noise", "exp_noise_ccc"), ("dt", "exp_dt", "exp_dt_ccc")):
    new, old, g = (
        load_results(f"results_no_demean/{fname}.npz"),
        load_results(f"results/{fname}.npz"),
        np.load(f"results/{gpu}.npz"),
    )
    labels = sorted({k.split("/")[0] for k in g.files if "/" in k}, key=float)
    print(f"{sweep} sweep  (new, raw data; [old, demeaned] where it exists)")
    for lab in labels:
        src = narrow_new if lab == "0.1" else {k.split("/", 1)[1]: v for k, v in new.items() if k.startswith(f"{lab}/")}
        srco = (
            narrow_old if lab == "0.1" else {k.split("/", 1)[1]: v for k, v in old.items() if k.startswith(f"{lab}/")}
        )
        t = src["truth"]
        cells = []
        for k in KEYS:
            s = f"{k.replace('_conditional', '').replace('_bivariate', '_biv')} {kendall(t, src[k]):+.2f}"
            if k in srco:
                s += f" [{kendall(t, srco[k]):+.2f}]"
            cells.append(s)
        f, r = g[f"{lab}/ccc"], g[f"{lab}/ccc_reverse"]
        cells.append(
            f"CCC {kendall(t, f):+.2f} (rev>fwd {np.mean(r > f):.0%}, windows {g[f'{lab}/ccc_settings'][:3].astype(int).tolist()})"
        )
        print(f"  {lab:5s} " + "  ".join(cells))

new, old = load_results("results_no_demean/exp_realisations.npz"), load_results("results/exp_realisations.npz")
print("realisations (GC and TE; new first-R subsets of the narrow-grid draw, old from seed 1):")
for R in (10, 20, 40, 80):
    t = new["truth"]
    print(
        f"  R={R:2d} "
        + "  ".join(
            f"{k} {kendall(t, new[f'{R}/{k}']):+.2f} [{kendall(old['truth'], old[f'{R}/{k}']):+.2f}]"
            for k in ("gc_conditional", "te_conditional")
        )
    )
lag_new, lag_old = (
    load_results("results_no_demean/exp_gc_lag_statespace.npz"),
    load_results("results/exp_gc_lag_statespace.npz"),
)
print(
    "lag order (conditional GC):",
    "  ".join(
        f"p={p} {kendall(lag_new['truth'], lag_new[f'gc_p{p}']):+.2f} [{kendall(lag_old['truth'], lag_old[f'gc_p{p}']):+.2f}]"
        for p in lag_new["lags"]
    ),
)
print(
    f"lag-2 / exact GC, median: new {np.median(lag_new['gc_p2'] / lag_new['pop_cond']):.1f} "
    f"[old {np.median(lag_old['gc_p2'] / lag_old['pop_cond']):.1f}]"
)
