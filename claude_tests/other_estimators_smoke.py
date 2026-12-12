"""One-point smoke test and timing of PCMCI and CCM (src/other_estimators.py)."""
import sys, time, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import numpy as np
from lkif_rank_causal_bench.causal_algorithms.pcmci import pcmci_link
from lkif_rank_causal_bench.causal_algorithms.ccm import ccm_link

X = np.load(REPO / "results" / "default_grid_samples.npy", mmap_mode="r")
for g in (0, 215):
    Xp = np.asarray(X[g], dtype=np.float64)
    t0 = time.time(); p = pcmci_link(Xp, 2, 1); t1 = time.time()
    c = ccm_link(Xp, 2, 1); t2 = time.time()
    print(f"point {g}: pcmci fwd {p[0]:.4f} (p={p[1]:.1e}) rev {p[2]:.4f} (p={p[3]:.2f}) "
          f"[{t1 - t0:.1f}s]   ccm fwd {c[0]:.3f} rev {c[1]:.3f} [{t2 - t1:.1f}s]")
