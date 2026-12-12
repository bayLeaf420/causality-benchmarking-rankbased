"""Configs, rank statistics, sampling warnings, the Benchmark class and the experiment registry."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lkif_rank_causal_bench.analysis.agreement import format_report, per_axis_agreement, rank_agreement, summarise
from lkif_rank_causal_bench.benchmark import Benchmark
from lkif_rank_causal_bench.causal_algorithms import build_algorithm
from lkif_rank_causal_bench.config import (
    AlgorithmSpec,
    ParameterGrid,
    RunConfig,
    SimulationConfig,
    SystemConfig,
    algorithm_from_entry,
    load_run_config,
    system_from_dict,
)
from lkif_rank_causal_bench.experiments import EXPERIMENTS, run_experiment
from lkif_rank_causal_bench.oscillator.checks import sampling_warnings
from lkif_rank_causal_bench.oscillator.grid import AXIS_NAMES
from lkif_rank_causal_bench.paths import CONFIGS
from lkif_rank_causal_bench.results import load_results, save_results

SMALL = SystemConfig(
    ParameterGrid(beta=(0.3, 1.5, 3), K=(0.8, 1.8, 3), mu=(0.3, 1.8, 3)),
    SimulationConfig(tau=(0.0, 30.0, 240), n_realisations=12, seed=3),
)
GC = AlgorithmSpec("gc", "gc_conditional", "gc_reverse", {"lag": 2, "gaussian_te_key": "te_gaussian"})
GC_BIV = AlgorithmSpec("gc", "gc_bivariate", None, {"lag": 2, "conditional": False})


@pytest.mark.parametrize(
    "path", sorted(p for p in CONFIGS.glob("*.yaml") if p.name != "base.yaml"), ids=lambda p: p.stem
)
def test_every_run_config_loads(path: Path) -> None:
    """Each run config resolves its parents and algorithm files into a valid RunConfig."""
    cfg = load_run_config(path)
    assert cfg.experiment in EXPERIMENTS and cfg.output.startswith("results/")
    assert cfg.system.grid.size > 0 and cfg.system.simulation.n_realisations > 1


def test_config_inheritance_and_overrides() -> None:
    """Extends merges dictionaries, algorithm entries take overrides, unknown keys are rejected."""
    short = load_run_config(CONFIGS / "wide_short.yaml")
    assert short.system.grid.K == (0.4, 2.2, 5) and short.system.simulation.tau == (0.0, 60.0, 600)
    assert short.system.simulation.q1 == 0.1  # inherited from base.yaml through wide_long.yaml
    ccc = next(a for a in short.algorithms if a.algorithm == "ccc")
    assert ccc.params["past"] == 200 and ccc.params["bins"] == 8  # ccc_short.yaml extends ccc.yaml
    spec = algorithm_from_entry({"use": "gc", "params": {"lag": 5}})
    assert spec.params["lag"] == 5 and spec.params["conditional"] is True and spec.reverse_key == "gc_reverse"
    with pytest.raises(KeyError, match="unknown"):
        system_from_dict({"grid": {"gamma": [0, 1, 2]}})


def test_rank_agreement_statistics() -> None:
    """Rank statistics ignore monotone distortion, handle NaN/constant input and reject shape mismatch."""
    t = np.linspace(0.0, 1.0, 40)
    s = rank_agreement(t, np.exp(3 * t))
    assert np.isclose(s["kendall_tau"], 1.0) and np.isclose(s["spearman_rho"], 1.0) and s["pearson_r"] < 0.95
    assert np.isclose(rank_agreement(t, -t)["kendall_tau"], -1.0)
    s = rank_agreement(np.array([1.0, 2.0, 3.0, 4.0, np.nan]), np.array([1.0, 2.0, 3.0, np.inf, 1.0]))
    assert s["n"] == 5 and s["n_finite"] == 3 and np.isclose(s["kendall_tau"], 1.0)
    assert np.isnan(rank_agreement(np.ones(10), np.arange(10.0))["pearson_r"])
    with pytest.raises(ValueError, match="shape mismatch"):
        rank_agreement(np.zeros(4), np.zeros(5))


def test_per_axis_agreement_reveals_what_the_global_tau_hides() -> None:
    """Per-axis tau has the right shapes and catches an inverted axis behind a high global tau."""
    truth = np.random.default_rng(0).random((4, 3, 5))
    assert per_axis_agreement(truth, truth, 0).shape == (3, 5) and per_axis_agreement(truth, truth, 2).shape == (4, 3)
    assert np.allclose(per_axis_agreement(truth, -truth, 1), -1.0)
    with pytest.raises(ValueError, match="two matching 3-D grids"):
        per_axis_agreement(np.zeros((2, 2)), np.zeros((2, 2)), 0)
    b, k, m = np.meshgrid(np.arange(4.0), np.arange(4.0), np.arange(4.0), indexing="ij")
    truth, inverted = b + 4 * k + 16 * m, -b + 4 * k + 16 * m
    assert rank_agreement(truth, inverted)["kendall_tau"] > 0.85
    assert np.allclose(per_axis_agreement(truth, inverted, 0), -1.0)
    rep = summarise(truth, truth, name="identity")
    assert set(rep["per_axis"]) == set(AXIS_NAMES) and "Kendall tau-b" in format_report(rep)


@pytest.mark.parametrize(
    "grid, sim, expected",
    [
        ({}, {"tau": (0.0, 10.0, 400)}, "oversampled"),
        ({"K": (0.25, 2.0, 4)}, {"tau": (0.0, 10.0, 200)}, "periods of the"),
        ({}, {"q1": 0.0}, "deterministic"),
        ({}, {"stationary": True, "beta2": 0.0}, "requires beta2 > 0"),
        ({}, {}, None),
    ],
)
def test_sampling_warnings(
    grid: dict[str, tuple[float, float, int]], sim: dict[str, object], expected: str | None
) -> None:
    """Oversampling, short windows, zero noise and undamped stationary runs are flagged; defaults are clean."""
    msgs = " ".join(sampling_warnings(ParameterGrid(**grid), SimulationConfig(**sim)))  # type: ignore[arg-type]
    assert (expected in msgs) if expected else msgs == ""


@pytest.fixture(scope="module")
def small_results() -> dict[str, np.ndarray]:
    """Truth plus conditional and bivariate GC on the small system."""
    return Benchmark(SMALL).run([GC, GC_BIV])


def test_benchmark_run_shapes_truth_and_direction(small_results: dict[str, np.ndarray]) -> None:
    """Grid-shaped finite results, truth in (0,1) with an exact-zero null, forward >> reverse, GC tracks mu."""
    r, shape = small_results, SMALL.grid.shape
    assert r["params_tensor"].shape == (*shape, 3) and r["lkif_full"].shape == (*shape, 4, 4)
    for key in ("truth", "truth_null", "truth_raw", "gc_conditional", "gc_bivariate", "gc_reverse", "te_gaussian"):
        assert r[key].shape == shape and np.all(np.isfinite(r[key])), key
    assert np.all(r["truth"] > 0) and np.all(r["truth"] < 1) and np.allclose(r["truth_null"], 0.0, atol=1e-12)
    assert np.all(r["gc_conditional"] > 0) and np.median(r["gc_conditional"]) > 20 * abs(np.median(r["gc_reverse"]))
    assert np.allclose(r["te_gaussian"], r["gc_conditional"] / 2)
    taus = per_axis_agreement(r["truth"], r["gc_conditional"], 2)
    assert np.median(taus[np.isfinite(taus)]) > 0.5


def test_benchmark_is_reproducible_and_selects_points(small_results: dict[str, np.ndarray]) -> None:
    """A fresh Benchmark gives identical results, and estimating chosen points matches the full grid there."""
    again = Benchmark(SMALL).run([GC])
    assert np.array_equal(again["gc_conditional"], small_results["gc_conditional"])
    gc_one = AlgorithmSpec("gc", "gc_conditional", None, {"lag": 2, "chunk": 1})
    picked = Benchmark(SMALL).estimate(build_algorithm("gc", gc_one.params), gc_one, points=[0, 13])
    assert np.allclose(picked["gc_conditional"], small_results["gc_conditional"].ravel()[[0, 13]], rtol=1e-10)


def test_results_roundtrip(small_results: dict[str, np.ndarray], tmp_path: Path) -> None:
    """save_results / load_results keep arrays and the stored configuration."""
    path = save_results(tmp_path / "bench.npz", small_results, {"n_realisations": 12})
    back = load_results(path)
    assert np.array_equal(back["truth"], small_results["truth"]) and back["config"]["n_realisations"] == 12


def test_setting_sweep_through_the_registry(tmp_path: Path) -> None:
    """A two-value noise sweep writes 'value/key' arrays and skips values already saved on a rerun."""
    tiny = replace(SMALL, grid=ParameterGrid(beta=(0.5, 0.5, 1), K=(1.3, 1.3, 1), mu=(0.5, 2.0, 3)))
    cfg = RunConfig(
        name="t",
        experiment="setting_sweep",
        output=str(tmp_path / "sweep.npz"),
        system=tiny,
        algorithms=(GC,),
        options={"fields": ["q1", "q2"], "values": [0.05, 0.2], "index_key": "qs"},
    )
    out = load_results(run_experiment(cfg))
    assert {"0.05/gc_conditional", "0.2/truth", "qs"} <= set(out) and out["0.2/gc_conditional"].shape == (1, 1, 3)
    mtime = Path(cfg.output).stat().st_mtime_ns
    run_experiment(cfg)
    assert Path(cfg.output).stat().st_mtime_ns == mtime
    with pytest.raises(KeyError, match="unknown experiment"):
        run_experiment(replace(cfg, experiment="nope"))
