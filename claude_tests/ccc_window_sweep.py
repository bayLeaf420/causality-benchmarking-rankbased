"""Find CCC hyperparameters that resolve the true direction on oscillator data."""
import sys, time, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from algorithms.ccc.ETC_and_CCC import CCC_calculation
from lkif_rank_causal_bench.oscillator.model import noise_covariance, TRUTH_ENTRY
from lkif_rank_causal_bench.oscillator.sampler import sample_oscillator_tensor

SRC, TGT = TRUTH_ENTRY          # 2 -> 1
TAU = (0.0, 60.0, 600)          # dt = 0.1, ~63 samples per driver period
G = noise_covariance(0.1, 0.1)

# one strongly coupled point and one weakly coupled point
pts = {"strong (mu=2.0)": (0.5, 1.3, 2.0), "weak (mu=0.25)": (0.5, 1.3, 0.25)}
series = {}
for label, pt in pts.items():
    out = sample_oscillator_tensor(
        1, jnp.asarray(pt).reshape(1, 1, 1, 3), TAU,
        (1.0, 0.0, -1.3, 0.0), (0.25,) * 4, jax.random.key(0), G=G,
    )
    series[label] = np.asarray(out[0, 0, 0, 0]).T      # (4, T)

combos = [
    # (past, present, jump, bins) -- CCC's design has present << past
    (90, 90, 90, 16),     # what experiments/ccc_vs_tc.py used
    (150, 15, 40, 8),
    (150, 15, 40, 4),
    (200, 20, 50, 4),
    (250, 25, 60, 4),
    (300, 30, 60, 2),
    (250, 25, 60, 2),
]

print(f"{'past/pres/jump/bins':<22}{'strong fwd':>12}{'strong rev':>12}"
      f"{'weak fwd':>12}{'sep':>10}")
print("-" * 70)
for past, present, jump, nb in combos:
    row = []
    for label in pts:
        s = series[label]
        fwd = jnp.asarray(np.stack([s[SRC], s[TGT]]), dtype=jnp.float32)
        rev = jnp.asarray(np.stack([s[TGT], s[SRC]]), dtype=jnp.float32)
        try:
            f = float(CCC_calculation(fwd, (past, present, jump), (nb, nb), 1e-6)[0])
            r = float(CCC_calculation(rev, (past, present, jump), (nb, nb), 1e-6)[0])
        except Exception as e:
            f = r = float("nan")
            print(f"  {type(e).__name__}: {str(e)[:80]}")
        row += [f, r]
    sf, sr, wf, wr = row
    print(f"{past}/{present}/{jump}/{nb:<14}{sf:>12.4f}{sr:>12.4f}{wf:>12.4f}"
          f"{sf - wf:>10.4f}")
