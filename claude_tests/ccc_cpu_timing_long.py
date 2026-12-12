"""CCC cost at the default long-window settings (640/64/200/8, n_time 1500).

Compile and execution are timed separately: the function is compiled ahead of
time and then executed twice. `benchmark.ccc_pairs` builds a fresh
jit(vmap(...)) on every call, so a second call through it recompiles and its
per-call figure includes compile time.

Run as-is for the default multi-threaded XLA; set CCC_SINGLE_THREAD=1 to pin
XLA to one thread, which is how parallel worker processes would run. Also
reports CPU time / wall time and peak memory.
"""
import os, sys, time, pathlib, resource
if os.environ.get("CCC_SINGLE_THREAD"):
    os.environ["XLA_FLAGS"] = ("--xla_cpu_multi_thread_eigen=false "
                               "intra_op_parallelism_threads=1")
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from algorithms.ccc.ETC_and_CCC import CCC_calculation
from lkif_rank_causal_bench.config import ParameterGrid, SimulationConfig
from lkif_rank_causal_bench.oscillator.grid import params_tensor
from lkif_rank_causal_bench.oscillator.model import TRUTH_ENTRY, noise_covariance
from lkif_rank_causal_bench.oscillator.sampler import sample_oscillator_tensor, to_estimator_layout


def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


grid = ParameterGrid(beta=(0.3, 1.5, 2), K=(1.2, 2.0, 2), mu=(0.6, 1.8, 2))
sim = SimulationConfig(n_realisations=4)
params = params_tensor(grid)
out = sample_oscillator_tensor(sim.n_realisations, params, sim.tau, sim.mean_init,
                               sim.sigma_init, jax.random.key(0),
                               G=noise_covariance(sim.q1, sim.q2))
Xg = to_estimator_layout(out)
n_calls = Xg.shape[0] * Xg.shape[1]
tr = (640, 64, 200)   # default CCC settings (configs/algorithms/ccc.yaml)
nb = (8, 8)
print(f"single thread: {bool(os.environ.get('CCC_SINGLE_THREAD'))}")
print(f"Xg {tuple(Xg.shape)}, settings {tr} bins {nb}, {n_calls} calls per batch")

SRC, TGT = TRUTH_ENTRY
flat = Xg[:, :, jnp.asarray((SRC, TGT)), :].reshape(
    n_calls, 2, Xg.shape[-1]).astype(jnp.float32)
fn = jax.jit(jax.vmap(lambda d: CCC_calculation(d, tr, nb, 1e-6)[0]))

t0, c0 = time.time(), cpu()
compiled = fn.lower(flat).compile()
t_compile = time.time() - t0
print(f"compile  : {t_compile:6.1f}s wall, cpu/wall = {(cpu() - c0) / t_compile:.2f}",
      flush=True)

for rep in range(2):
    t0, c0 = time.time(), cpu()
    r = np.asarray(compiled(flat))
    wall, cp = time.time() - t0, cpu() - c0
    print(f"execute {rep}: {wall:6.1f}s wall, {wall / n_calls * 1000:6.0f} ms per call, "
          f"cpu/wall = {cp / wall:.2f}", flush=True)

print("values:\n", np.array2string(r.reshape(Xg.shape[0], Xg.shape[1]), precision=4))
print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
