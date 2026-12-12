"""Recount the surrogate tests with the correct rank rule p <= alpha.

With S = 19 surrogates the smallest attainable p is 1 / 20 = 0.05, so the
strict p < 0.05 used in exp_false_positives(_te) can never reject. This
reads the saved p-values and reports both rules, plus how many points sit at
the minimum p (observed above every surrogate).
"""
import pathlib
import numpy as np
REPO = pathlib.Path(__file__).resolve().parents[1]
d = np.load(REPO / "results" / "exp_false_positives.npz")
t = np.load(REPO / "results" / "exp_false_positives_te.npz")
for name, p in (("GC trial-shuffle forward", d["gc_p_surrogate"]),
                ("GC trial-shuffle reverse", d["gc_rev_p_surrogate"]),
                ("TE trial-shuffle forward (27 pts)", t["fwd_p"]),
                ("TE trial-shuffle reverse (27 pts)", t["rev_p"])):
    print(f"{name:34s} p<0.05: {(p < 0.05).mean():.3f}   p<=0.05: {(p <= 0.05).mean():.3f}   "
          f"median p {np.median(p):.3f}")
# where does the observed reverse GC sit among its surrogates?
obs = np.load(REPO / "results" / "default_grid.npz")["gc_reverse"]
s = d["gc_rev_surrogates"]
print(f"GC reverse: observed median {np.median(obs):+.2e}, surrogate median {np.median(s):+.2e}")
print(f"GC reverse: fraction of points where observed exceeds every surrogate "
      f"{(obs > s.max(0)).mean():.3f}")
