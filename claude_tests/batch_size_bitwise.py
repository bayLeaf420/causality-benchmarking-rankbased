"""Is a GC / CCC value at one point bitwise identical whatever the vmap batch size?

The refactor is checked by recomputing one grid point and comparing it bitwise
with stored results. Those were computed in batches (GC: 4 grid points per
vmapped call; CCC: 32 (point, realisation) pairs). This checks whether a
batch of 1 reproduces them, or whether the check must use the same batches.
"""
import sys, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from lkif_rank_causal_bench.causal_algorithms.granger import gc_grid
from algorithms.ccc.ETC_and_CCC import CCC_calculation

X = np.load(REPO / "results" / "default_grid_samples.npy", mmap_mode="r")
with np.load(REPO / "results" / "default_grid.npz", allow_pickle=True) as f:
    stored_gc, stored_ccc = f["gc_conditional"].ravel(), f["ccc_per_realisation"]
Xd = np.load(REPO / "results" / "exp_realisations.npz")
for g in (0, 107):
    c0 = (g // 4) * 4
    batch4 = np.asarray(gc_grid(jnp.asarray(np.asarray(X[c0:c0 + 4], np.float64)), 1, 2, 2))[g - c0]
    batch1 = np.asarray(gc_grid(jnp.asarray(np.asarray(X[g:g + 1], np.float64)), 1, 2, 2))[0]
    print(f"GC point {g}: batch4 == batch1 bitwise: {batch4 == batch1}  (diff {batch4 - batch1:.1e})")

fn = jax.jit(jax.vmap(lambda d: CCC_calculation(d, (640, 64, 200), (8, 8), 1e-6)[0]))
g = 0
pairs = np.stack([np.asarray(X[g, r])[[2, 1]] for r in range(10)]).astype(np.float32)
one = np.asarray(fn(jnp.asarray(pairs)))
print("CCC point 0, 10 realisations, batch 10 == stored (batch 32):",
      np.array_equal(one, stored_ccc[g, :10]), np.abs(one - stored_ccc[g, :10]).max())
