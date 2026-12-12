"""The grid run with options.samples_from uses the stored samples: demeaned GC reproduces the stored stationary GC.

    python claude_tests/check_samples_from.py
"""

from dataclasses import replace
from pathlib import Path

import numpy as np

from lkif_rank_causal_bench.config import AlgorithmSpec, load_run_config
from lkif_rank_causal_bench.experiments.grid import run_grid
from lkif_rank_causal_bench.results import load_results

out = Path("claude_tests/logs/check_samples_from.npz")
out.unlink(missing_ok=True)
cfg = load_run_config("configs/no_demean/stationary.yaml")
gc = AlgorithmSpec(algorithm="gc", key="gc_conditional", reverse_key=None, params={"demean": True})
run_grid(replace(cfg, output=str(out), algorithms=(gc,)))
got, want = load_results(out)["gc_conditional"], load_results("results/exp_stationary.npz")["gc_conditional"]
print(f"all 216 points equal stored: {np.allclose(got, want, rtol=1e-12)} (max rel diff {np.max(np.abs(got / want - 1)):.1e})")
out.unlink()
