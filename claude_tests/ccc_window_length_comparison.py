"""Did lengthening ccc_past fix CCC, or only fix its directionality?

Two runs of the same 5x5x5 grid:

    short : tau=(0,60,600),   ccc_past=200  -> 1.28 driver periods at K_min
    long  : tau=(0,150,1500), ccc_past=640  -> 4.1  driver periods at K_min

The short run had CCC ranking the *reverse* direction above the forward one at
every point in the K=0.4 slice. The question here is whether the longer window
also improves CCC's rank agreement with the LKIF ground truth, or whether
directionality and ranking are limited by different things.
"""
import sys, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
from scipy.stats import kendalltau

from lkif_rank_causal_bench.results import load_results

RUNS = {
    "short (past=200, n_time=600,  R=10)": REPO / "results/benchmark_ccc.npz",
    "long  (past=640, n_time=1500, R=8)": REPO / "results/benchmark_ccc_long.npz",
}

loaded = {}
for label, path in RUNS.items():
    if not path.exists():
        print(f"[skip] {label}: {path.name} not present")
        continue
    loaded[label] = load_results(path)

np.set_printoptions(precision=4, suppress=True, linewidth=140)

print("=" * 78)
print("global rank agreement with normalised LKIF T(x2 -> v1)")
print("=" * 78)
print(f"{'run':<38}{'ccc tau':>10}{'gc tau':>10}{'ccc fwd>rev':>13}{'sep':>8}")
for label, r in loaded.items():
    truth, ccc, rev, gc = r["truth"], r["ccc"], r["ccc_reverse"], r["gc_conditional"]
    ct = kendalltau(truth.ravel(), ccc.ravel(), variant="b")[0]
    gt = kendalltau(truth.ravel(), gc.ravel(), variant="b")[0]
    sep = np.median(ccc) / max(abs(np.median(rev)), 1e-12)
    print(f"{label:<38}{ct:>+10.4f}{gt:>+10.4f}{np.mean(ccc > rev):>13.2f}{sep:>8.1f}")

print()
print("=" * 78)
print("per-K breakdown: does the >=4 periods rule hold in the long run?")
print("=" * 78)
for label, r in loaded.items():
    p = r["params_tensor"]
    K = p[0, :, 0, 1]
    cfg = r["config"]
    dt = (cfg["tau"][1] - cfg["tau"][0]) / (cfg["tau"][2] - 1)
    past = cfg["ccc_past"]
    truth, ccc, rev = r["truth"], r["ccc"], r["ccc_reverse"]
    print(f"\n{label}")
    print(f"{'K':>6}{'periods':>9}{'ccc fwd':>10}{'ccc rev':>10}"
          f"{'fwd>rev':>9}{'tau':>9}")
    for j, k in enumerate(K):
        periods = (past * dt) / (2 * np.pi / k)
        f, v, t = ccc[:, j, :], rev[:, j, :], truth[:, j, :]
        tau = kendalltau(t.ravel(), f.ravel(), variant="b")[0]
        print(f"{k:>6.2f}{periods:>9.2f}{f.mean():>+10.4f}{v.mean():>+10.4f}"
              f"{np.mean(f > v):>9.2f}{tau:>+9.4f}")

print()
print("=" * 78)
print("where is the residual reverse false positive?")
print("=" * 78)
for label, r in loaded.items():
    p = r["params_tensor"]
    beta, K, mu = p[:, 0, 0, 0], p[0, :, 0, 1], p[0, 0, :, 2]
    rev, ccc = r["ccc_reverse"], r["ccc"]
    i = np.unravel_index(np.argmax(rev), rev.shape)
    print(f"{label}")
    print(f"   max reverse {rev[i]:+.4f} at beta={beta[i[0]]:.2f} "
          f"K={K[i[1]]:.2f} mu={mu[i[2]]:.2f}  (forward there {ccc[i]:+.4f})")
    # how concentrated is the damage?
    bad = rev > ccc
    print(f"   points where reverse beats forward: {bad.sum()}/{bad.size}")
    for ax, name in ((0, "beta"), (1, "K"), (2, "mu")):
        frac = bad.mean(axis=tuple(a for a in range(3) if a != ax))
        print(f"      by {name:<5}: {np.array2string(frac, precision=2)}")

print()
print("=" * 78)
print("conclusion check: is CCC's ranking limited by realisation noise?")
print("=" * 78)
for label, r in loaded.items():
    per = r["ccc_per_realisation"]
    ccc = r["ccc"]
    sd = per.std(axis=1, ddof=1).mean()
    sem = sd / np.sqrt(per.shape[1])
    print(f"{label}")
    print(f"   single-estimate sd {sd:.4f}, sem over {per.shape[1]} "
          f"realisations {sem:.4f}, grid signal spread {ccc.std():.4f}"
          f"  -> sem/signal = {sem / ccc.std():.2f}")
