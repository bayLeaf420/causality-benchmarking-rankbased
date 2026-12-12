import sys, time, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from lkif_rank_causal_bench.causal_algorithms import CCC
from lkif_rank_causal_bench.config import ParameterGrid, SimulationConfig
from lkif_rank_causal_bench.oscillator.grid import params_tensor
from lkif_rank_causal_bench.oscillator.model import noise_covariance
from lkif_rank_causal_bench.oscillator.sampler import sample_oscillator_tensor, to_estimator_layout

grid = ParameterGrid(beta=(0.3, 1.5, 2), K=(0.8, 1.8, 2), mu=(0.3, 1.8, 2))
sim = SimulationConfig(tau=(0.0, 60.0, 600), n_realisations=4)
params = params_tensor(grid)
out = sample_oscillator_tensor(sim.n_realisations, params, sim.tau, sim.mean_init,
                               sim.sigma_init, jax.random.key(0),
                               G=noise_covariance(sim.q1, sim.q2))
Xg = np.asarray(to_estimator_layout(out))
print("Xg", Xg.shape, "-> 8 grid x 4 real = 32 CCC calls")

idx = np.arange(Xg.shape[0])

for chunk in (8, 32):
    t0 = time.time()
    r = CCC(past=200, present=20, jump=50, chunk=chunk).estimate(Xg, 2, 1, idx).per_realisation
    dt = time.time() - t0
    print(f"chunk={chunk:3d}: {dt:6.1f}s total, {dt/32*1000:6.0f} ms per call "
          f"(includes one compile)", flush=True)

# second pass, compiled
t0 = time.time()
r = CCC(past=200, present=20, jump=50, chunk=32).estimate(Xg, 2, 1, idx).per_realisation
dt = time.time() - t0
print(f"warm chunk=32: {dt:.1f}s -> {dt/32*1000:.0f} ms per call")
print("ccc values:\n", np.array2string(r, precision=4))
