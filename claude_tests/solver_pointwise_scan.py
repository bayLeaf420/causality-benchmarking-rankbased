import sys, time, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from lkif_rank_causal_bench.lkif.transient import integrate_point
from lkif_rank_causal_bench.oscillator.model import noise_covariance
from lkif_rank_causal_bench.oscillator.grid import params_tensor_from_ranges

TAU = (0.0, 60.0, 600)
SIG = (0.25,) * 4
G = noise_covariance(0.1, 0.1)
params = params_tensor_from_ranges({"beta": (0.25, 2.25, 5), "K": (0.4, 2.2, 5),
                                  "mu": (0.25, 2.25, 5)})
flat = np.asarray(params).reshape(-1, 3)

print("scanning 125 points at rtol=1e-6 atol=1e-9 max_steps=100k ...", flush=True)
bad = []
for i, p in enumerate(flat):
    try:
        integrate_point(jnp.asarray(p), TAU, SIG, G,
                          rtol=1e-6, atol=1e-9, max_steps=100_000)
    except Exception:
        bad.append((i, tuple(round(float(v), 3) for v in p)))
print(f"failures: {len(bad)}/125")
for i, p in bad[:10]:
    print("   ", i, p)

if bad:
    i, p = bad[0]
    print(f"\nretrying point {p} with looser settings:", flush=True)
    for rtol, atol, ms in [(1e-6, 1e-8, 1_000_000),
                           (1e-5, 1e-8, 1_000_000),
                           (1e-4, 1e-7, 1_000_000)]:
        t0 = time.time()
        try:
            out = integrate_point(jnp.asarray(flat[i]), TAU, SIG, G,
                                    rtol=rtol, atol=atol, max_steps=ms)
            print(f"   rtol={rtol} atol={atol}: OK  truth(2,1)={float(out[2,1])/60:.6f}"
                  f"  ({time.time()-t0:.1f}s)", flush=True)
        except Exception as e:
            print(f"   rtol={rtol} atol={atol}: FAILED ({time.time()-t0:.1f}s)", flush=True)
