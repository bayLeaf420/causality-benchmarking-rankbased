import sys, time, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from algorithms.ccc.ETC_and_CCC import CCC_calculation
from oscillators import damped_driven_oscillator, driving_force

ref = np.load(REPO / 'experiments/ccc/CCC_Comparison_Py.npz')['arr_0']

t = jnp.linspace(0, 20, 2000)
omega_vals = jnp.linspace(0.2, 6.2, 80)
params = [25, 17, 3, 0.4, 0, 1.7, 0]

idx = [0, 1, 7, 20, 40, 60, 79]
t0 = time.time()
got = []
for i in idx:
    params[-1] = omega_vals[i]
    x_i, *_ = damped_driven_oscillator(t, params)
    F_i = driving_force(t, params)
    data = jnp.stack([F_i, x_i]).astype(jnp.float32)
    got.append(float(CCC_calculation(data, (90, 90, 90), (12, 12), 1e-6)[0]))
got = np.array(got)
print(f"{len(idx)} curves in {time.time()-t0:.1f}s")
print("reference:", np.array2string(ref[idx], precision=8))
print("recomputed:", np.array2string(got, precision=8))
print("max abs diff:", np.max(np.abs(got - ref[idx])))
