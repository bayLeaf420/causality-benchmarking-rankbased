"""The CCC implementation in src/algorithms/ccc (tested, not modified): binning, ETC, CCC, MATLAB match."""

# The anchor is test_matches_matlab_reference: experiments/ccc/CCC_Comparison_Py.npz is
# the 80-curve sweep that matched the MATLAB implementation; any change to ETC or the
# binning must reproduce it.

from pathlib import Path
from typing import Any, cast

import jax.numpy as jnp
import numpy as np
import pytest

from algorithms.ccc.ETC_and_CCC import CCC_calculation, ETC_jit
from algorithms.ccc.ETC_helpers import bin_timeseries, dimensionsToOne
from oscillators import damped_driven_oscillator, driving_force

REF_PATH = Path(__file__).resolve().parents[1] / "experiments" / "ccc" / "CCC_Comparison_Py.npz"
SETTINGS = ((200, 20, 50), (8, 8))


def test_binning_range_sentinel_constant_and_length() -> None:
    """Bins lie in [0, n); -1.0 is ordinary data; a constant window is safe; a wrong length raises."""
    b = bin_timeseries(jnp.asarray(np.random.default_rng(0).normal(size=64)), 64, 8)
    assert b.dtype == jnp.int32 and 0 <= int(b.min()) and int(b.max()) <= 7
    assert int(bin_timeseries(jnp.asarray([-1.0, -1.0, 0.0, 1.0, 2.0, -3.0, -1.0, 4.0]), 8, 4).min()) >= 0
    const = bin_timeseries(jnp.full((32,), 2.5), 32, 8)
    assert int(const.min()) == 0 and int(const.max()) == 0
    with pytest.raises(ValueError, match="x shape is different"):
        bin_timeseries(jnp.zeros(10), 11, 4)


def test_joint_encoding_is_injective() -> None:
    """Joint (cause, effect) symbols do not collide, or ETC would count the wrong pairs."""
    a, b = np.meshgrid(np.arange(5), np.arange(7), indexing="ij")
    joint = np.asarray(dimensionsToOne(jnp.stack([jnp.asarray(a.ravel()), jnp.asarray(b.ravel())]), 7))
    assert len(np.unique(joint)) == 35 and joint.min() == 0 and joint.max() == 34


def test_etc_bounds_and_complexity_order() -> None:
    """Normalised ETC lies in [0, 1] (single and joint) and noise needs more steps than a square wave."""
    rng = np.random.default_rng(1)
    for n in (32, 64, 128):
        assert 0.0 <= float(ETC_jit(jnp.asarray(rng.normal(size=n)), n, 8, 1e-6)[2]) <= 1.0
    assert 0.0 <= float(ETC_jit(jnp.zeros(32), 32, 4, 1e-6)[2]) <= 1.0
    assert 0.0 <= float(ETC_jit(jnp.asarray(rng.normal(size=(2, 64))), 64, (4, 4), 1e-6, is_joint=True)[2]) <= 1.0
    periodic = float(ETC_jit(jnp.asarray(np.tile([0.0, 1.0], 128)), 256, 4, 1e-6)[2])
    noise = float(ETC_jit(jnp.asarray(np.random.default_rng(2).normal(size=256)), 256, 4, 1e-6)[2])
    assert noise > periodic


@pytest.mark.skipif(not REF_PATH.exists(), reason="reference sweep not present")
def test_matches_matlab_reference() -> None:
    """Five of the 80 MATLAB-matched curves are reproduced to 1e-7."""
    ref = np.load(REF_PATH)["arr_0"]
    t = jnp.linspace(0, 20, 2000)
    omega = jnp.linspace(0.2, 6.2, 80)
    params = [25, 17, 3, 0.4, 0, 1.7, 0]
    for i in (0, 1, 7, 40, 79):
        params[-1] = omega[i]
        x_i, *_ = damped_driven_oscillator(t, cast(Any, params))
        data = jnp.stack([driving_force(t, cast(Any, params)), x_i]).astype(jnp.float32)
        assert np.isclose(float(CCC_calculation(data, (90, 90, 90), (12, 12), 1e-6)[0]), ref[i], atol=1e-7)


def test_ccc_windows_scale_invariance_and_direction() -> None:
    """Window count is right, rescaling changes nothing, overlong windows raise, x -> y beats y -> x."""
    data = jnp.asarray(np.random.default_rng(5).normal(size=(2, 600)), dtype=jnp.float32)
    assert CCC_calculation(data, *SETTINGS, 1e-6)[1].shape == ((600 - 220) // 50 + 1,)
    data = jnp.asarray(np.random.default_rng(4).normal(size=(2, 300)), dtype=jnp.float32)
    a = float(CCC_calculation(data, (150, 15, 40), (8, 8), 1e-6)[0])
    assert np.isclose(a, float(CCC_calculation(data * 7.5, (150, 15, 40), (8, 8), 1e-6)[0]), atol=1e-7)
    with pytest.raises(ValueError, match="past \\+ present"):
        CCC_calculation(jnp.zeros((2, 100)), (80, 40, 20), (4, 4), 1e-6)
    rng = np.random.default_rng(6)
    x = rng.normal(size=600)
    y = np.zeros(600)
    for t in range(1, 600):
        y[t] = 0.5 * y[t - 1] + 1.5 * x[t - 1] + 0.2 * rng.normal()
    fwd = float(CCC_calculation(jnp.asarray(np.stack([x, y]), dtype=jnp.float32), *SETTINGS, 1e-6)[0])
    rev = float(CCC_calculation(jnp.asarray(np.stack([y, x]), dtype=jnp.float32), *SETTINGS, 1e-6)[0])
    assert fwd > rev and fwd > 0.0
