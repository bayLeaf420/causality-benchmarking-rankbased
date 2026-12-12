"""Turn the raw output of remote_pcmci_bootstrap.py into results/exp_bootstrap_pcmci.npz.

Kendall tau per replicate uses the package's tau_profile, so the file matches what
`python -m lkif_rank_causal_bench run configs/bootstrap_pcmci.yaml` would write.
Two replicate fits are recomputed with the package's PCMCI as a cross-check.

    python claude_tests/remote_pcmci_import.py results/pcmci_bootstrap_raw.npz
"""

import sys

import numpy as np

from lkif_rank_causal_bench.causal_algorithms.pcmci import pcmci_link
from lkif_rank_causal_bench.experiments.bootstrap import tau_profile
from lkif_rank_causal_bench.oscillator.model import TRUTH_ENTRY
from lkif_rank_causal_bench.results import load_results, save_results

raw = np.load(sys.argv[1])
stored = load_results("results/exp_other_estimators.npz")
truth, shape = stored["truth"], stored["truth"].shape
fwd, rev, idx = raw["fwd"], raw["rev"], raw["idx"]
assert np.isfinite(fwd).all() and fwd.shape[1] == truth.size, "incomplete or smoke-test output"

# the same draws as experiments/bootstrap.py with seed 0
rng = np.random.default_rng(int(raw["seed"]))
assert all(np.array_equal(rng.integers(0, idx.shape[1], idx.shape[1]), row) for row in idx)

X = np.load("results/default_grid_samples.npy", mmap_mode="r")
for b, g in ((0, 7), (len(idx) - 1, 150)):
    f, _, r, _ = pcmci_link(np.asarray(X[g][idx[b]]), *TRUTH_ENTRY)
    print(f"replicate {b} point {g}: remote {fwd[b, g]:.12f} / {rev[b, g]:.12f}, local {f:.12f} / {r:.12f}")
    assert np.isclose(f, fwd[b, g], rtol=1e-8) and np.isclose(r, rev[b, g], rtol=1e-8)

taus = np.array([tau_profile(truth, f.reshape(shape)) for f in fwd])
out = {
    "pcmci_point": np.array(tau_profile(truth, stored["pcmci"])),
    "pcmci_taus": taus,
    "pcmci_rev_frac": (rev > fwd).mean(axis=1),
    "method": np.array("replacement", dtype=object),
    "seconds_remote": raw["seconds"],
}
lo, hi = np.percentile(taus, [2.5, 97.5], axis=0)
print(f"pcmci: global tau {out['pcmci_point'][0]:+.3f}, 2.5-97.5 % [{lo[0]:+.3f}, {hi[0]:+.3f}] (B = {len(taus)})")
print(save_results("results/exp_bootstrap_pcmci.npz", out))
