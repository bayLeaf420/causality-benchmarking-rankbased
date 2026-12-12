import sys, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
import numpy as np
from scipy.stats import kendalltau
from lkif_rank_causal_bench.results import load_results
r = load_results(REPO / 'results/benchmark_ccc.npz')
p = r['params_tensor']; K = p[0,:,0,1]
truth, ccc, rev, gc = r['truth'], r['ccc'], r['ccc_reverse'], r['gc_conditional']
dt = 60/599; past = 200
print(f"{'K':>6}{'periods in past':>17}{'ccc fwd':>10}{'ccc rev':>10}"
      f"{'fwd>rev':>9}{'tau vs truth':>14}{'gc tau':>9}")
for j, k in enumerate(K):
    per = (2*np.pi/k) / (past*dt)      # driver periods inside the past window
    f, v, t = ccc[:,j,:], rev[:,j,:], truth[:,j,:]
    tau = kendalltau(t.ravel(), f.ravel(), variant='b')[0]
    gtau = kendalltau(t.ravel(), gc[:,j,:].ravel(), variant='b')[0]
    print(f"{k:>6.2f}{1/per:>17.2f}{f.mean():>10.4f}{v.mean():>10.4f}"
          f"{np.mean(f>v):>9.2f}{tau:>14.4f}{gtau:>9.4f}")

for lo in (0, 2):
    m = slice(lo, None)
    t, f, v = truth[:,m,:], ccc[:,m,:], rev[:,m,:]
    print(f"\nK >= {K[lo]:.2f}:  global tau = "
          f"{kendalltau(t.ravel(), f.ravel(), variant='b')[0]:+.4f}   "
          f"fwd>rev = {np.mean(f>v):.2f}   "
          f"separation = {f.mean()/abs(v.mean()):.1f}x")
