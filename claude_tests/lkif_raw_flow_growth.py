import sys, time, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp, numpy as np
from lkif_rank_causal_bench.lkif.transient import lkif_integral_grid
from lkif_rank_causal_bench.oscillator.model import noise_covariance, make_system_matrix
from lkif_rank_causal_bench.lkif.flow import raw_flow
from lkif_rank_causal_bench.oscillator.sampler import propagator
from lkif_rank_causal_bench.oscillator.grid import params_tensor_from_ranges
TAU=(0.0,60.0,600); SIG=(0.25,)*4; G=noise_covariance(0.1,0.1)
params = params_tensor_from_ranges({"beta":(0.25,2.25,5),"K":(0.4,2.2,5),"mu":(0.25,2.25,5)})

# how big does the RAW flow integrand get over the window?
A = make_system_matrix(0.25, 2.2, 2.25)
S0 = np.diag(np.asarray(SIG)**2)
print("raw |T(x2->v1)| vs tau (beta=0.25, K=2.2, mu=2.25):")
for t in (1.0, 10.0, 30.0, 60.0):
    P, Q = propagator(A, G, t)
    S = np.asarray(P) @ S0 @ np.asarray(P).T + np.asarray(Q)
    f = np.asarray(raw_flow(jnp.asarray(A), jnp.asarray(S)))
    print(f"   tau={t:5.1f}: raw(2,1)={f[2,1]:+12.4f}   Sigma[1,1]={S[1,1]:.4e} Sigma[2,2]={S[2,2]:.4e}")

for ms in (100_000, 1_000_000):
    t0=time.time()
    try:
        g = np.asarray(lkif_integral_grid(params, TAU, SIG, G=G, max_steps=ms, raw=True))
        print(f"RAW grid max_steps={ms}: OK ({time.time()-t0:.1f}s)", flush=True)
        break
    except Exception:
        print(f"RAW grid max_steps={ms}: FAILED ({time.time()-t0:.1f}s)", flush=True)
