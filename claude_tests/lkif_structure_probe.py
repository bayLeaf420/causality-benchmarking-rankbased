import jax, numpy as np
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import sys
import pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from lkif_rank_causal_bench.oscillator.model import make_system_matrix
from lkif_rank_causal_bench.lkif.flow import raw_flow, normalise_flow
from lkif_rank_causal_bench.lkif.transient import integrate_point, lkif_integral_grid
from lkif_rank_causal_bench.oscillator.grid import params_tensor_from_ranges

TAU=(0.0,10.0,100); SIG=(0.25,0.25,0.25,0.25)
out = integrate_point(jnp.array([0.5,1.0,0.4]), TAU, SIG, rtol=1e-8, atol=1e-10, max_steps=1_000_000)
np.set_printoptions(precision=4, suppress=True)
print("integral of normalised flow over [0,10]:\n", np.asarray(out))
print("row/col meaning: entry (i,j) = T(i->j)")
print("T(x3->x2) i.e. (2,1):", out[2,1], "   T(x2->x3) i.e. (1,2):", out[1,2])

P = {"beta":(0.25,2.25,3), "K":(0.25,2.25,3), "mu":(0.25,2.25,3)}
p = params_tensor_from_ranges(P)
g = lkif_integral_grid(p, TAU, SIG)
print("grid shape", g.shape, "finite:", bool(jnp.all(jnp.isfinite(g))))
print("T(2->1) slice over beta (K,mu fixed idx0):", np.asarray(g[:,0,0,2,1]))
# check instantaneous normalisation
A = make_system_matrix(0.5,1.0,0.4)
S = jnp.diag(jnp.array(SIG)**2)
nf = normalise_flow(raw_flow(A,S))
print("colsums at t0:", np.asarray(nf.sum(axis=0)))
