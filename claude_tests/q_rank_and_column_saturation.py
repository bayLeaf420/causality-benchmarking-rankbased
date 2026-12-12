import sys, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from lkif_rank_causal_bench.oscillator.model import make_system_matrix, noise_covariance
from lkif_rank_causal_bench.lkif.transient import lkif_integral_grid
from lkif_rank_causal_bench.lkif.flow import raw_flow, normalise_flow
from lkif_rank_causal_bench.oscillator.sampler import propagator
from lkif_rank_causal_bench.oscillator.grid import params_tensor_from_ranges

np.set_printoptions(precision=4, suppress=False, linewidth=130)

print("=" * 70)
print("CLAIM: Q is rank-2 (noise only on velocities)")
print("=" * 70)
A = make_system_matrix(0.5, 1.3, 0.8)
G = noise_covariance(0.1, 0.1)
for dt in (0.1, 0.025):
    P, Q = propagator(A, G, dt)
    Qn = np.asarray(Q)
    ev = np.linalg.eigvalsh(Qn)
    print(f"dt={dt}: eigvals(Q) = {ev}")
    print(f"        rank={np.linalg.matrix_rank(Qn)}  cond={ev[-1]/ev[0]:.3e}")
    print(f"        Q[0,0]={Qn[0,0]:.4e}  (q1*dt^3/3 = {0.1*dt**3/3:.4e})")
    L = np.asarray(jnp.linalg.cholesky(Q + 1e-24 * jnp.eye(4)))
    print(f"        cholesky all finite: {np.all(np.isfinite(L))}")
# G = 0 case
P, Q = propagator(A, jnp.zeros((4, 4)), 0.1)
L = np.asarray(jnp.linalg.cholesky(Q + 1e-24 * jnp.eye(4)))
print(f"G=0: Q max={np.max(np.abs(np.asarray(Q))):.2e}, cholesky finite: {np.all(np.isfinite(L))}")

print()
print("=" * 70)
print("CLAIM: 'columns 0,2,3 saturate to 1' holds only for noise-free, beta2=0")
print("=" * 70)
p = params_tensor_from_ranges({"beta": (0.5, 0.5, 1), "K": (1.3, 1.3, 1), "mu": (0.8, 0.8, 1)})
TAU = (0.0, 10.0, 2)
for label, kw in [
    ("noise-free, beta2=0", {}),
    ("G=(0.1,0.1), beta2=0", {"G": noise_covariance(0.1, 0.1)}),
    ("noise-free, beta2=0.3", {"beta2": 0.3}),
    ("G=(0.1,0.1), beta2=0.3", {"G": noise_covariance(0.1, 0.1), "beta2": 0.3}),
]:
    g = np.asarray(lkif_integral_grid(p, TAU, (0.25,) * 4, **kw))[0, 0, 0] / 10.0
    colsum = g.sum(axis=0)
    print(f"{label:24s} col-sums = {colsum}   truth(2,1)={g[2,1]:.4f} null(1,2)={g[1,2]:.1e}")
    print(f"{'':24s} col3 entries: T(2->3)={g[2,3]:.4f}")
