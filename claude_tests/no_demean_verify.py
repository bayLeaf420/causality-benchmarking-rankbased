"""Verify the server results (no demeaning, CPU job + GPU CCC) and compare them with the demeaned results.

1. Same systems: the truth arrays of the new grid files equal the stored ones.
2. Same samples for GPU CCC: the per-point sample fingerprints saved by ccc_gpu_sweeps.py equal those
   of the package's sampler here (rebuilt block by block to keep memory low).
3. GPU vs CPU CCC on the narrow grid (q = 0.1 / dt = 0.1 against the stored CPU run).
4. Kendall tau and direction-error rate of every estimator, demeaned (old) against raw (new).

    python claude_tests/no_demean_verify.py
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from lkif_rank_causal_bench.analysis.agreement import kendall
from lkif_rank_causal_bench.config import load_run_config
from lkif_rank_causal_bench.oscillator.grid import params_tensor
from lkif_rank_causal_bench.oscillator.model import noise_covariance
from lkif_rank_causal_bench.oscillator.sampler import sample_block, to_estimator_layout
from lkif_rank_causal_bench.results import load_results

OLD, NEW = "results", "results_no_demean"
GRIDS = {
    "wide short": "benchmark_ccc.npz",
    "wide long": "benchmark_ccc_long.npz",
    "narrow": "default_grid.npz",
    "stationary": "exp_stationary.npz",
    "outside box": "exp_outside_box.npz",
}
EST = [
    ("GC cond.", "gc_conditional", "gc_reverse"),
    ("GC biv.", "gc_bivariate", None),
    ("TE cond.", "te_conditional", "te_conditional_reverse"),
    ("TE biv.", "te_bivariate", "te_bivariate_reverse"),
    ("PCMCI", "pcmci", "pcmci_reverse"),
    ("CCM", "ccm", "ccm_reverse"),
]


def old_grid(name: str) -> dict:
    """Stored (demeaned) results; the narrow grid's PCMCI and CCM live in exp_other_estimators.npz."""
    d = load_results(f"{OLD}/{GRIDS[name]}")
    if name == "narrow":
        d.update(
            {k: v for k, v in load_results(f"{OLD}/exp_other_estimators.npz").items() if k.startswith(("pcmci", "ccm"))}
        )
    return d


def fingerprint(sim) -> np.ndarray:  # noqa: ANN001
    """Sum over realisations and time per point and variable, as ccc_gpu_sweeps.py stores it."""
    grid = load_run_config("configs/no_demean/default_grid.yaml").system.grid
    params = params_tensor(grid)
    R = sim.n_realisations
    keys = jax.random.split(jax.random.key(sim.seed), (R, *params.shape[:-1]))
    G = jnp.asarray(noise_covariance(sim.q1, sim.q2))
    static = (tuple(sim.tau), tuple(float(m) for m in sim.mean_init), tuple(float(s) for s in sim.sigma_init))
    total = 0.0
    for i in range(0, R, sim.realisation_block):
        block = sample_block(params, keys[i : i + sim.realisation_block], *static, G, float(sim.beta2), False, 0)
        total = total + np.asarray(to_estimator_layout(block), dtype=np.float64).sum(axis=(1, 3))
    return total


def main() -> None:
    """Run the four checks and print the comparison."""
    print("1. same systems (truth arrays equal):")
    for name, f in GRIDS.items():
        print(
            f"   {name:12s} {np.array_equal(load_results(f'{OLD}/{f}')['truth'], load_results(f'{NEW}/{f}')['truth'])}"
        )

    print("2. GPU CCC samples = package samples (fingerprints, rtol 1e-9):")
    base = load_run_config("configs/no_demean/default_grid.yaml").system.simulation
    tau_of = {"0.05": (0.0, 150.0, 3001), "0.1": (0.0, 150.0, 1500), "0.2": (0.0, 150.0, 751), "0.4": (0.0, 150.0, 376)}
    for sweep in ("noise", "dt"):
        g = np.load(f"{OLD}/exp_{sweep}_ccc.npz")
        for label in sorted({k.split("/")[0] for k in g.files if "/" in k}, key=float):
            sim = (
                replace(base, q1=float(label), q2=float(label))
                if sweep == "noise"
                else replace(base, tau=tau_of[label])
            )
            fp = fingerprint(sim)
            ok = np.allclose(g[f"{label}/sample_fingerprint"], fp, rtol=1e-9, atol=1e-6)
            print(
                f"   {sweep:5s} {label:5s} {'OK' if ok else 'MISMATCH'} "
                f"(max rel {np.max(np.abs(g[f'{label}/sample_fingerprint'] - fp) / (np.abs(fp) + 1)):.1e})",
                flush=True,
            )

    print("3. GPU vs stored CPU CCC, narrow grid (216 points):")
    cpu = load_results(f"{OLD}/default_grid.npz")
    truth = cpu["truth"]
    gn, gd = np.load(f"{OLD}/exp_noise_ccc.npz"), np.load(f"{OLD}/exp_dt_ccc.npz")
    print(
        f"   noise 0.1 == dt 0.1 on the GPU: {np.array_equal(gn['0.1/ccc_per_realisation'], gd['0.1/ccc_per_realisation'])}"
    )
    pr_c, pr_g = np.asarray(cpu["ccc_per_realisation"]), gn["0.1/ccc_per_realisation"]
    diff = np.abs(pr_g - pr_c)
    print(f"   per realisation: {np.mean(diff > 1e-6):.1%} of {diff.size} values differ > 1e-6, max {diff.max():.1e}")
    pm = np.abs(gn["0.1/ccc"] - cpu["ccc"])
    sem = np.asarray(cpu["ccc_sem"])
    print(
        f"   point means: max |GPU - CPU| {pm.max():.1e}, median {np.median(pm):.1e}; "
        f"median realisation SEM {np.median(sem):.1e}"
    )
    for lab, f, r in (("CPU", cpu["ccc"], cpu["ccc_reverse"]), ("GPU", gn["0.1/ccc"], gn["0.1/ccc_reverse"])):
        print(f"   {lab}: tau {kendall(truth, f):+.3f}, reverse > forward {np.mean(r > f):.1%}")

    print("4. demeaned (old) -> raw (new): Kendall tau | reverse > forward")
    for name, f in GRIDS.items():
        o, n = old_grid(name), load_results(f"{NEW}/{f}")
        t = n["truth"]
        cells = []
        for lab, key, rev in EST:
            if key not in o or key not in n:
                continue
            s = f"{lab} {kendall(t, o[key]):+.2f}->{kendall(t, n[key]):+.2f}"
            if rev and rev in o:
                s += f" | {np.mean(o[rev] > o[key]):.0%}->{np.mean(n[rev] > n[key]):.0%}"
            cells.append(s)
        print(f"   {name}:")
        for c in cells:
            print(f"      {c}")


if __name__ == "__main__":
    main()
