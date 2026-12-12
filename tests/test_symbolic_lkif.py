"""Legacy symbolic LKIF (src/algorithms/tc.py, kept untouched) as an oracle for the ODE route."""

# The symbolic matrix is no longer used for results, but it is derived by a
# completely different route (sympy matrix exponential vs diffrax stepping), so
# agreement is strong evidence neither has an index or convention error. The
# oracle test is `slow` (lambdifying 2.6M-character entries takes ~30 s):
# run it with `pytest -m slow`.

from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
from scipy.linalg import expm

from algorithms import tc
from algorithms.tc import _normalised_information_flow, _symbolic_information_flow
from lkif_rank_causal_bench.lkif.flow import raw_flow
from lkif_rank_causal_bench.oscillator.model import make_system_matrix

jax.config.update("jax_enable_x64", True)  # tighter tolerances for numeric checks

# ---------------------------------------------------------------- fixtures / consts

TAU_INIT = (0.0, 1.0, 6)  # (start, end, n_points)
SIGMA_INIT = (1.0, 1.0, 1.0, 1.0)
PARAMS = {"beta": (0.3, 0.6, 2), "K": (0.8, 1.2, 2), "mu": (0.4, 0.7, 2)}

# structurally nonzero T(i->j) entries: exactly where A[j, i] != 0
NONZERO_ENTRIES = {(1, 0), (0, 1), (1, 1), (2, 1), (3, 2), (2, 3)}


@pytest.fixture(scope="session", autouse=True)
def _prime_cache() -> Iterator[None]:
    """Pin the symbolic cache to ./results and load it (no recompute)."""
    cache_dir = Path("./results").resolve()
    tc.CACHE_PATH_SIF = cache_dir / "symbolic_flow_cache.pkl"
    tc.CACHE_PATH_NSIF = cache_dir / "normalised_flow_cache.pkl"

    assert tc.CACHE_PATH_SIF.exists(), (
        f"expected cached symbolic expr at {tc.CACHE_PATH_SIF}; "
        "run `python src/algorithms/tc.py` once to generate it before testing"
    )
    _symbolic_information_flow()
    _normalised_information_flow()
    yield


# ---------------------------------------------------------------- symbolic layer


def test_symbolic_shapes() -> None:
    """The symbolic flow, covariance and mean have the expected shapes and symbols."""
    info, sigma, mean, symbols, mean_symbols = _symbolic_information_flow()
    assert info.shape == (4, 4)
    assert sigma.shape == (4, 4)
    assert mean.shape == (4, 1)
    assert len(symbols) == 9
    assert len(mean_symbols) == 4


def test_symbolic_cache_roundtrip() -> None:
    """A second call is served from the cache and returns the same matrix."""
    assert tc.CACHE_PATH_SIF.exists()
    a = _symbolic_information_flow()
    b = _symbolic_information_flow()  # second call hits the cache
    assert a[0] == b[0]  # sympy Matrix structural equality


def test_symbolic_structural_pattern() -> None:
    """T(i->j) is identically zero wherever A[j, i] == 0."""
    info, *_ = _symbolic_information_flow()
    for i in range(4):
        for j in range(4):
            if (i, j) not in NONZERO_ENTRIES:
                assert info[i, j] == 0, f"({i},{j}) should be identically zero"


# ---------------------------------------------------------------- oracle: symbolic vs ODE


@pytest.mark.slow
@pytest.mark.parametrize(
    "tau_v, beta_v, K_v, mu_v",
    [
        (0.5, 0.5, 1.3, 0.4),
        (1.7, 1.2, 0.7, 1.1),
        (3.0, 0.2, 2.0, 0.9),
    ],
)
def test_raw_flow_matches_symbolic(tau_v: float, beta_v: float, K_v: float, mu_v: float) -> None:
    """raw_flow on e^{At} Sigma0 e^{A't} equals the symbolic T(i->j) (agree to ~1e-16)."""
    sigma = (0.25, 0.25, 0.25, 0.25)

    A = np.asarray(make_system_matrix(beta_v, K_v, mu_v))
    S0 = np.diag(np.asarray(sigma) ** 2)
    E = expm(A * tau_v)  # tau_0 = 0
    S = E @ S0 @ E.T
    numeric = np.asarray(raw_flow(jnp.asarray(A), jnp.asarray(S)))

    info, _, _, symbols, _ = _symbolic_information_flow()
    tau, tau_0, beta, K, mu, s11, s22, s33, s44 = symbols
    subs = {tau_0: 0.0, s11: sigma[0], s22: sigma[1], s33: sigma[2], s44: sigma[3]}

    symbolic = np.zeros((4, 4))
    for i, j in NONZERO_ENTRIES:
        f = sp.lambdify((tau, beta, K, mu), cast(Any, info)[i, j].subs(subs), modules="numpy", cse=True)
        symbolic[i, j] = float(f(tau_v, beta_v, K_v, mu_v))

    assert np.allclose(numeric, symbolic, atol=1e-12), f"ODE route and symbolic route disagree:\n{numeric}\n{symbolic}"


# ---------------------------------------------------------------- cache-path change


def test_cache_paths_derived_from_cache_dir() -> None:
    """Both cache files live in the same directory under their fixed names."""
    assert tc.CACHE_PATH_SIF.parent == tc.CACHE_PATH_NSIF.parent
    assert tc.CACHE_PATH_SIF.name == "symbolic_flow_cache.pkl"
    assert tc.CACHE_PATH_NSIF.name == "normalised_flow_cache.pkl"
