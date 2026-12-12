import sys, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
import numpy as np
from scipy.stats import kendalltau
from lkif_rank_causal_bench.results import load_results

r = load_results(REPO / 'results/benchmark_ccc.npz')
p = r['params_tensor']
beta = p[:, 0, 0, 0]; K = p[0, :, 0, 1]; mu = p[0, 0, :, 2]
truth, ccc, rev = r['truth'], r['ccc'], r['ccc_reverse']
gc = r['gc_conditional']
sem = r['ccc_sem']

np.set_printoptions(precision=4, suppress=True, linewidth=140)
print("beta:", beta, "\nK:   ", K, "\nmu:  ", mu)

print("\n=== CCC vs coupling (averaged over beta, K) ===")
print("mu       ", np.array2string(mu, precision=2))
print("truth    ", np.array2string(truth.mean(axis=(0, 1)), precision=4))
print("ccc fwd  ", np.array2string(ccc.mean(axis=(0, 1)), precision=4))
print("ccc rev  ", np.array2string(rev.mean(axis=(0, 1)), precision=4))
print("gc       ", np.array2string(gc.mean(axis=(0, 1)), precision=4))

print("\n=== CCC vs K (averaged over beta, mu) ===")
print("K        ", np.array2string(K, precision=2))
print("ccc fwd  ", np.array2string(ccc.mean(axis=(0, 2)), precision=4))
print("ccc rev  ", np.array2string(rev.mean(axis=(0, 2)), precision=4))
print("truth    ", np.array2string(truth.mean(axis=(0, 2)), precision=4))

print("\n=== directionality, paired per grid point ===")
print(f"fraction of points with fwd > rev : {np.mean(ccc > rev):.3f}")
print(f"fraction with fwd > 0             : {np.mean(ccc > 0):.3f}")
print(f"mean |ccc_sem| (noise on the mean): {sem.mean():.5f}")
print(f"ccc fwd  range: [{ccc.min():+.4f}, {ccc.max():+.4f}]")
print(f"ccc rev  range: [{rev.min():+.4f}, {rev.max():+.4f}]")

i = np.unravel_index(np.argmax(rev), rev.shape)
print(f"\nworst reverse false positive {rev[i]:+.4f} at "
      f"beta={beta[i[0]]:.2f} K={K[i[1]]:.2f} mu={mu[i[2]]:.2f}"
      f"  (fwd there = {ccc[i]:+.4f})")

print("\n=== restricted to the upper half of the coupling range ===")
hi = slice(len(mu) // 2, None)
print(f"fwd mean {ccc[:, :, hi].mean():+.4f}  rev mean {rev[:, :, hi].mean():+.4f}"
      f"  -> separation {ccc[:,:,hi].mean()/abs(rev[:,:,hi].mean()):.1f}x")
t = kendalltau(truth[:, :, hi].ravel(), ccc[:, :, hi].ravel(), variant='b')[0]
print(f"Kendall tau vs truth on that subgrid: {t:+.4f}")

print("\n=== is CCC's signal-to-noise the limit? ===")
per = r['ccc_per_realisation']           # (n_grid, n_real)
print(f"per-realisation sd (pooled): {per.std(axis=1, ddof=1).mean():.4f}")
print(f"spread of the grid means:    {ccc.std():.4f}")
print(f"=> sd of a single estimate is "
      f"{per.std(axis=1, ddof=1).mean() / ccc.std():.2f}x the grid-wide signal")
