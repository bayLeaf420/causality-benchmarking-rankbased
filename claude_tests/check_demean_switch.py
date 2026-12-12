"""Regression check for the demean switch: defaults reproduce the stored (demeaned) values; TE workers do not change TE.

    python claude_tests/check_demean_switch.py
"""

import numpy as np

from lkif_rank_causal_bench.causal_algorithms.ccm import CCM
from lkif_rank_causal_bench.causal_algorithms.granger import GrangerCausality
from lkif_rank_causal_bench.causal_algorithms.pcmci import PCMCI
from lkif_rank_causal_bench.causal_algorithms.transfer_entropy import KraskovTE
from lkif_rank_causal_bench.results import load_results

if __name__ == "__main__":
    X = np.load("results/default_grid_samples.npy", mmap_mode="r")
    idx = np.array([7, 150])
    Xi = np.asarray(X[idx])
    d, o = load_results("results/default_grid.npz"), load_results("results/exp_other_estimators.npz")
    checks = {}
    seq = KraskovTE(workers=1).estimate(Xi, 2, 1, idx).values
    checks["TE default == stored"] = np.allclose(seq, d["te_conditional"].ravel()[idx], rtol=1e-12)
    checks["TE workers=2 == workers=1"] = np.array_equal(seq, KraskovTE(workers=2).estimate(Xi, 2, 1, idx).values)
    nd1 = KraskovTE(workers=1, demean=False).estimate(Xi, 2, 1, idx).values
    checks["TE no-demean, workers=2 == workers=1"] = np.array_equal(
        nd1, KraskovTE(workers=2, demean=False).estimate(Xi, 2, 1, idx).values
    )
    checks["GC default == stored"] = np.allclose(
        GrangerCausality().estimate(Xi, 2, 1, idx).values, d["gc_conditional"].ravel()[idx], rtol=1e-9
    )
    checks["PCMCI default == stored"] = np.allclose(
        PCMCI(workers=2).estimate(Xi, 2, 1, idx).values, o["pcmci"].ravel()[idx], rtol=1e-9
    )
    checks["CCM default == stored"] = np.allclose(
        CCM(workers=2).estimate(Xi, 2, 1, idx).values, o["ccm"].ravel()[idx], rtol=1e-12
    )
    for name, ok in checks.items():
        print(f"{name}: {'OK' if ok else 'FAIL'}")
    for cls, kw in ((GrangerCausality, {}), (KraskovTE, {"workers": 1}), (PCMCI, {"workers": 2}), (CCM, {"workers": 2})):
        a = cls(**kw).estimate(Xi, 2, 1, idx).values
        b = cls(demean=False, **kw).estimate(Xi, 2, 1, idx).values
        print(f"{cls.__name__}: demeaned {np.round(a, 4)}  raw {np.round(b, 4)}")
