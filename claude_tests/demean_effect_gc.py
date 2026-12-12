"""What ensemble demeaning changes: GC on the default grid with and without it, scored against LKIF.

Recomputes conditional and bivariate GC (lag 2) on results/default_grid_samples.npy
with ensemble_demean True and False, checks the True case against the stored values,
and prints Kendall tau (global, beta, K, mu), the reverse-larger rate and the ratio
of raw to demeaned GC. Also prints how large the ensemble mean is relative to the
spread across realisations.

    python claude_tests/demean_effect_gc.py
"""

import jax
import numpy as np

from lkif_rank_causal_bench.causal_algorithms.granger import gc_from_trials
from lkif_rank_causal_bench.experiments.bootstrap import tau_profile
from lkif_rank_causal_bench.oscillator.model import TRUTH_ENTRY
from lkif_rank_causal_bench.results import load_results

jax.config.update("jax_enable_x64", True)
stored = load_results("results/default_grid.npz")
truth, shape = stored["truth"], stored["truth"].shape
X = np.load("results/default_grid_samples.npy", mmap_mode="r")  # (points, R, vars, T)
src, tgt = TRUTH_ENTRY
print("samples", X.shape, "source", src, "target", tgt)

# size of the deterministic mean against the across-realisation spread, per variable
names = ["x1", "v1", "x2", "v2"]
ratio = []
for g in range(X.shape[0]):
    x = np.asarray(X[g], dtype=np.float64)
    m, s = np.abs(x.mean(axis=0)), x.std(axis=0)  # (vars, T)
    ratio.append([np.sqrt(np.mean(m[v] ** 2) / np.mean(s[v] ** 2)) for v in range(4)])
ratio = np.array(ratio)
print("rms(ensemble mean) / rms(spread), median over points [5 %, 95 %]:")
for v, n in enumerate(names):
    print(f"  {n}: {np.median(ratio[:, v]):.2f} [{np.percentile(ratio[:, v], 5):.2f}, {np.percentile(ratio[:, v], 95):.2f}]")

out = {}
for demean in (True, False):
    for label, cond in (("conditional", None), ("bivariate", [])):
        fwd = np.array([float(gc_from_trials(np.asarray(X[g], np.float64), tgt, src, 2, cond, demean)) for g in range(X.shape[0])])
        rev = np.array([float(gc_from_trials(np.asarray(X[g], np.float64), src, tgt, 2, cond, demean)) for g in range(X.shape[0])])
        out[demean, label] = (fwd, rev)
        t = tau_profile(truth, fwd.reshape(shape))
        print(f"demean={demean!s:5} {label:11}: tau global {t[0]:+.3f}  beta {t[1]:+.3f}  K {t[2]:+.3f}  mu {t[3]:+.3f}  "
              f"reverse larger {np.mean(rev > fwd) * 100:5.1f} %  median fwd {np.median(fwd):.4f}  median rev {np.median(rev):.2e}")

ok = np.allclose(out[True, "conditional"][0], np.asarray(stored["gc_conditional"]).ravel(), rtol=1e-6)
print("demeaned conditional GC matches stored:", ok)
for label in ("conditional", "bivariate"):
    r = out[False, label][0] / out[True, label][0]
    print(f"raw / demeaned forward GC, {label}: median {np.median(r):.2f} [{r.min():.2f}, {r.max():.2f}]")
