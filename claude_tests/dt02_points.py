"""dt = 0.2: which points' samples differ between the server and here, and does the server's CPU job share them?

If the GPU fingerprints differ from the local ones at exactly the points where the server CPU job's GC
differs from GC on local samples, both server jobs drew the same (server) samples.

    python claude_tests/dt02_points.py
"""

from dataclasses import replace

import numpy as np

from lkif_rank_causal_bench.causal_algorithms.granger import GrangerCausality
from lkif_rank_causal_bench.config import load_run_config
from lkif_rank_causal_bench.oscillator.sampler import sample_grid
from lkif_rank_causal_bench.results import load_results

system = load_run_config("configs/no_demean/dt_sweep.yaml").system
sim = replace(system.simulation, tau=(0.0, 150.0, 751))
X = sample_grid(system.grid, sim)  # 216 x 40 x 4 x 751 float64, ~210 MB
fp_local = X.sum(axis=(1, 3))
fp_gpu = np.load("results/exp_dt_ccc.npz")["0.2/sample_fingerprint"]
bad_fp = np.where(~np.isclose(fp_gpu, fp_local, rtol=1e-9, atol=1e-6).all(axis=1))[0]
print(f"points whose GPU-script samples differ from local: {bad_fp.tolist()}")

idx = np.arange(X.shape[0])
gc_local = GrangerCausality(lag=2, demean=False).estimate(X, 2, 1, idx).values
gc_server = np.asarray(load_results("results_no_demean/exp_dt.npz")["0.2/gc_conditional"]).ravel()
bad_gc = np.where(~np.isclose(gc_local, gc_server, rtol=1e-8))[0]
print(f"points whose server CPU-job GC differs from GC on local samples: {bad_gc.tolist()}")
print(f"same set: {np.array_equal(bad_fp, bad_gc)}")
params = load_results("results_no_demean/exp_dt.npz")
pt = np.asarray(load_results("results_no_demean/default_grid.npz")["params_tensor"]).reshape(-1, 3)
for i in bad_fp[:6]:
    print(f"  point {i}: (beta, K, mu) = {np.round(pt[i], 2)}, GC local {gc_local[i]:.4f}, server {gc_server[i]:.4f}")

t_old = load_results("results/exp_stationary.npz")["truth"]
t_new = load_results("results_no_demean/exp_stationary.npz")["truth"]
print(f"stationary truth: max rel diff {np.max(np.abs(t_new / t_old - 1)):.1e}")
