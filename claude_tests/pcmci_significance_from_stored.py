"""PCMCI detection and false-positive rates from the stored p-values (no new runs).

The stored p is the smallest analytic ParCorr MCI p-value over lags 1..2, so the
rate is shown raw (p <= 0.05) and with a Bonferroni factor of 2 for the two lags.
"""

from pathlib import Path

import numpy as np

FILES = {
    "default": "results/exp_other_estimators.npz",
    "wide_short": "results/benchmark_ccc.npz",
    "wide_long": "results/benchmark_ccc_long.npz",
    "stationary": "results/exp_stationary.npz",
    "outside": "results/exp_outside_box.npz",
}
ALPHA = 0.05

root = Path(__file__).resolve().parents[1]
print(f"{'grid':<11} {'n':>4}  {'fwd p<=a':>9} {'rev p<=a':>9}  {'fwd 2p<=a':>10} {'rev 2p<=a':>10}  {'rev p min':>9}")
for name, rel in FILES.items():
    z = np.load(root / rel)
    fwd, rev = z["pcmci_p"].ravel(), z["pcmci_reverse_p"].ravel()
    ok = np.isfinite(fwd) & np.isfinite(rev)
    fwd, rev = fwd[ok], rev[ok]
    print(
        f"{name:<11} {fwd.size:>4}  {np.mean(fwd <= ALPHA):>9.1%} {np.mean(rev <= ALPHA):>9.1%}"
        f"  {np.mean(2 * fwd <= ALPHA):>10.1%} {np.mean(2 * rev <= ALPHA):>10.1%}  {rev.min():>9.2g}"
    )
