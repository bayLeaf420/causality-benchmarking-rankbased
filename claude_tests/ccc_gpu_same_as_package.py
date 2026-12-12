"""The standalone GPU script's sampler gives bit-identical samples to the package's sample_grid.

    python claude_tests/ccc_gpu_same_as_package.py
"""

import importlib.util
from dataclasses import replace

import numpy as np

from lkif_rank_causal_bench.config import ParameterGrid, load_run_config
from lkif_rank_causal_bench.oscillator.sampler import sample_grid

spec = importlib.util.spec_from_file_location("standalone", "claude_tests/ccc_gpu/ccc_gpu_sweeps.py")
sa = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
spec.loader.exec_module(sa)  # type: ignore[union-attr]

for name, label in (("dt_sweep", "0.4"), ("noise_sweep", "0.01")):
    cfg = load_run_config(f"configs/no_demean/{name}.yaml")
    change = sa.SWEEPS["dt" if name == "dt_sweep" else "noise"][2](label)
    system = cfg.system
    if name == "noise_sweep":  # smaller grid to keep memory low; same code path
        system = replace(system, grid=ParameterGrid(**sa.SMOKE_GRID))
        grid = sa.SMOKE_GRID
    else:
        grid = sa.GRID
    sim = replace(system.simulation, **{k: tuple(v) if isinstance(v, tuple) else v for k, v in change.items()})
    a = sample_grid(system.grid, sim)
    b = sa.sample_grid(grid, {**sa.SIM, **change})
    print(f"{name} {label}: shape {a.shape}, bit-identical: {np.array_equal(a, b)}")
