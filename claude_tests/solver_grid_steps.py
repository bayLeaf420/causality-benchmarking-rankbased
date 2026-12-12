import sys, time, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from lkif_rank_causal_bench.lkif.transient import lkif_integral_grid
from lkif_rank_causal_bench.oscillator.model import noise_covariance
from lkif_rank_causal_bench.oscillator.grid import params_tensor_from_ranges
TAU=(0.0,60.0,600); SIG=(0.25,)*4; G=noise_covariance(0.1,0.1)
params = params_tensor_from_ranges({"beta":(0.25,2.25,5),"K":(0.4,2.2,5),"mu":(0.25,2.25,5)})
for ms in (100_000, 1_000_000, 4_000_000):
    t0=time.time()
    try:
        g = lkif_integral_grid(params, TAU, SIG, G=G, max_steps=ms)
        g = np.asarray(g)
        print(f"max_steps={ms:>9}: OK ({time.time()-t0:.1f}s) truth range "
              f"[{g[...,2,1].min()/60:.4f}, {g[...,2,1].max()/60:.4f}]", flush=True)
        break
    except Exception as e:
        print(f"max_steps={ms:>9}: FAILED ({time.time()-t0:.1f}s)", flush=True)
