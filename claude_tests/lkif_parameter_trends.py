import jax, numpy as np, sys
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from lkif_rank_causal_bench.lkif.transient import integrate_point, lkif_integral_grid
from lkif_rank_causal_bench.oscillator.grid import params_tensor_from_ranges
np.set_printoptions(precision=4, suppress=True)
TAU=(0.0,10.0,100); SIG=(0.25,0.25,0.25,0.25)
for K in (0.5, 1.0, 1.7):
    out = np.asarray(integrate_point(jnp.array([0.5,K,0.4]), TAU, SIG, rtol=1e-8, atol=1e-10, max_steps=1_000_000))
    print(f"K={K}: (3,2)={out[3,2]:.4f} (2,3)={out[2,3]:.4f} (2,1)={out[2,1]:.4f}  colsums={out.sum(0)}")
# vary mu, check monotone trend of T(x3->x2)
P={"beta":(0.5,0.5,1),"K":(1.3,1.3,1),"mu":(0.1,2.0,6)}
g=np.asarray(lkif_integral_grid(params_tensor_from_ranges(P),TAU,SIG))
print("mu sweep T(x3->x2):", g[0,0,:,2,1])
P={"beta":(0.1,3.0,6),"K":(1.3,1.3,1),"mu":(0.5,0.5,1)}
g=np.asarray(lkif_integral_grid(params_tensor_from_ranges(P),TAU,SIG))
print("beta sweep T(x3->x2):", g[:,0,0,2,1])
