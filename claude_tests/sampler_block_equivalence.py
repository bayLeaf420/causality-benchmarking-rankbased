"""Does sampling realisations in blocks give the same trajectories as one call?

sample_oscillator_tensor(realisation_block=...) splits every key up front and
slices them per block, so the random draws are the same. Different compiled
batch shapes can still round differently, so this reports the size of any
difference rather than asserting bit equality.
"""
import sys, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
from lkif_rank_causal_bench.oscillator.sampler import sample_oscillator_tensor
from lkif_rank_causal_bench.oscillator.model import noise_covariance
from lkif_rank_causal_bench.oscillator.grid import params_tensor_from_ranges

p = params_tensor_from_ranges({"beta": (0.3, 2, 3), "K": (1, 2, 2), "mu": (0.5, 2, 2)})
kw = dict(G=noise_covariance(0.1, 0.1))
args = (20, p, (0, 30, 300), (1, 0, -1.3, 0), (0.25,) * 4, jax.random.key(3))
a = np.asarray(sample_oscillator_tensor(*args, realisation_block=100, **kw))
b = np.asarray(sample_oscillator_tensor(*args, realisation_block=6, **kw))
print("shape", a.shape)
print("bit identical  :", np.array_equal(a, b))
print("max abs diff   :", np.abs(a - b).max())
print("max abs value  :", np.abs(a).max())
print("initial states identical:", np.array_equal(a[..., 0, :], b[..., 0, :]))
