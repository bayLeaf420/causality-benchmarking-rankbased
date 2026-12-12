"""Cost and sanity of iDTxl's Kraskov TE on the default-grid samples.

TE x2 -> v1 is the conditional mutual information

    I( v1(t) ; x2(t-1), x2(t-2) | v1, x1, v2 at t-1, t-2 )

i.e. the nonparametric counterpart of conditional GC at lag 2, on the same
ensemble-demeaned data GC uses. For a Gaussian process TE = GC / 2, so the
Kraskov value should land near the stored GC / 2. Reports seconds per
estimate against the number of pooled realisations, to size the full run.
"""
import sys, time, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import numpy as np
from lkif_rank_causal_bench.causal_algorithms.transfer_entropy import te_inputs, kraskov_te

X = np.load(REPO / "results" / "default_grid_samples.npy", mmap_mode="r")
with np.load(REPO / "results" / "default_grid.npz", allow_pickle=True) as f:
    gc = f["gc_conditional"].ravel()
    gc_rev = f["gc_reverse"].ravel()

for g in (0, 107, 215):
    for n_real in (10, 20, 40):
        Xp = np.asarray(X[g, :n_real], dtype=np.float64)
        for label, src, tgt, ref in (("fwd", 2, 1, gc[g] / 2), ("rev", 1, 2, gc_rev[g] / 2)):
            t0 = time.time()
            te = kraskov_te(*te_inputs(Xp, src, tgt, lag=2), k=4, threads=4)
            dt = time.time() - t0
            print(f"point {g:3d}  R={n_real:2d}  N={Xp.shape[0] * (Xp.shape[2] - 2):6d}  {label}: "
                  f"TE {te:+.4f} nats  (GC/2 = {ref:+.4f})  {dt:6.1f}s", flush=True)
