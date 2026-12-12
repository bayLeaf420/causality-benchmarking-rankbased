import sys, time, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
"""Does CCC track the coupling monotonically, and with how many realisations?"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from scipy.stats import kendalltau
from algorithms.ccc.ETC_and_CCC import CCC_calculation
from lkif_rank_causal_bench.oscillator.model import noise_covariance, TRUTH_ENTRY
from lkif_rank_causal_bench.lkif.transient import lkif_integral_grid, time_average
from lkif_rank_causal_bench.oscillator.sampler import sample_oscillator_tensor, to_estimator_layout
from lkif_rank_causal_bench.oscillator.grid import params_tensor_from_ranges

SRC, TGT = TRUTH_ENTRY
TAU = (0.0, 60.0, 600)
G = noise_covariance(0.1, 0.1)
R = 8

params = params_tensor_from_ranges({"beta": (0.5, 0.5, 1), "K": (1.3, 1.3, 1),
                                  "mu": (0.25, 2.25, 6)})
truth = np.asarray(time_average(
    lkif_integral_grid(params, TAU, (0.25,) * 4, G=G), TAU))[0, 0, :, SRC, TGT]

out = sample_oscillator_tensor(R, params, TAU, (1.0, 0.0, -1.3, 0.0),
                               (0.25,) * 4, jax.random.key(1), G=G)
Xg = to_estimator_layout(out)          # (6, R, 4, 600)

for (past, present, jump, nb) in [(150, 15, 40, 8), (200, 20, 50, 8), (150, 15, 25, 8)]:
    fwd_all, rev_all = [], []
    for g in range(Xg.shape[0]):
        f_r, r_r = [], []
        for r in range(R):
            s = np.asarray(Xg[g, r])
            fwd = jnp.asarray(np.stack([s[SRC], s[TGT]]), dtype=jnp.float32)
            rev = jnp.asarray(np.stack([s[TGT], s[SRC]]), dtype=jnp.float32)
            f_r.append(float(CCC_calculation(fwd, (past, present, jump), (nb, nb), 1e-6)[0]))
            r_r.append(float(CCC_calculation(rev, (past, present, jump), (nb, nb), 1e-6)[0]))
        fwd_all.append(np.mean(f_r)); rev_all.append(np.mean(r_r))
    fwd_all = np.array(fwd_all); rev_all = np.array(rev_all)
    tau = kendalltau(truth, fwd_all, variant="b")[0]
    print(f"past={past} present={present} jump={jump} bins={nb}  (mean over R={R})")
    print(f"   truth      {np.array2string(truth, precision=4)}")
    print(f"   ccc fwd    {np.array2string(fwd_all, precision=4)}")
    print(f"   ccc rev    {np.array2string(rev_all, precision=4)}")
    print(f"   Kendall tau vs truth = {tau:+.4f}   fwd/|rev| = "
          f"{np.mean(fwd_all)/max(np.mean(np.abs(rev_all)),1e-12):.1f}\n", flush=True)
