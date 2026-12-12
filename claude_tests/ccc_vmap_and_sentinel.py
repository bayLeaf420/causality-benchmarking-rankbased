import sys, time, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from algorithms.ccc.ETC_and_CCC import CCC_calculation

# short series so this is cheap on CPU
rng = np.random.default_rng(0)
L = 120
x = rng.normal(size=L)
y = np.zeros(L)
for t in range(1, L):
    y[t] = 0.6 * y[t - 1] + 1.2 * x[t - 1] + 0.3 * rng.normal()
data = jnp.asarray(np.stack([x, y]), dtype=jnp.float32)   # (2, L), cause first

print("--- 1. single CCC call ---", flush=True)
t0 = time.time()
mean, arr = CCC_calculation(data, (30, 15, 15), (8, 8), 1e-6)
print(f"CCC={float(mean):+.5f} windows={np.asarray(arr)} ({time.time()-t0:.1f}s)", flush=True)

print("\n--- 2. vmapped over a batch (what the grid driver needs) ---", flush=True)
batch = jnp.stack([data, data * 1.0, data * 0.5])          # (3, 2, L)
try:
    t0 = time.time()
    out = jax.vmap(lambda d: CCC_calculation(d, (30, 15, 15), (8, 8), 1e-6)[0])(batch)
    print(f"OK: {np.asarray(out)} ({time.time()-t0:.1f}s)", flush=True)
except Exception as e:
    print(f"FAILED: {type(e).__name__}: {str(e)[:400]}", flush=True)

print("\n--- 3. data containing exactly -1.0 (the sentinel) ---", flush=True)
bad = np.array(data)
bad[0, 5] = -1.0
try:
    mean2, _ = CCC_calculation(jnp.asarray(bad), (30, 15, 15), (8, 8), 1e-6)
    print(f"OK: CCC={float(mean2):+.5f}", flush=True)
except Exception as e:
    print(f"FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
