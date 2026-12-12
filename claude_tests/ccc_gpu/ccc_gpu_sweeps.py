"""Standalone: CCC for the noise and sampling-interval sweeps on GPUs. Needs only numpy and jax.

Self-contained copy for the GPU server: the CCC code is algorithms/ccc (copied unchanged from
src/algorithms/ccc), and the sampling functions below are copies (code unchanged) of
src/lkif_rank_causal_bench/oscillator/ (sampler.py, model.py, grid.py). The settings are those of
configs/base.yaml and configs/no_demean/{noise_sweep,dt_sweep}.yaml (narrow grid, 40 realisations,
seed 0, float64), so the samples are the ones the CPU job uses for GC, TE, PCMCI and CCM. They are
drawn on the CPU; only CCC runs on the GPUs, in batches spread round-robin over every visible GPU.

CCC windows: --windows time (default) keeps the time span of 640 / 64 / 200 samples at dt = 0.1,
i.e. 1280 / 128 / 400 at dt = 0.05, 320 / 32 / 100 at dt = 0.2 and 160 / 16 / 50 at dt = 0.4;
--windows samples keeps 640 / 64 / 200 samples, which does not fit dt = 0.4 (skipped).

    python ccc_gpu_sweeps.py check             # sampler and GPU CCC against stored CPU values; timing
    python ccc_gpu_sweeps.py run --smoke       # whole path on an 8-point grid, 2 realisations
    python ccc_gpu_sweeps.py run --batch 1024  # both sweeps -> results/exp_noise_ccc.npz, exp_dt_ccc.npz

Each output also stores a fingerprint of the samples (sum over realisations and time, per point
and variable), so they can be compared with the CPU job's samples afterwards. Safe to rerun:
sweep values already saved are skipped.
"""

import argparse
import os
import sys
import time
from functools import partial
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # take GPU memory as needed

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)  # as the package does, before any array exists

sys.path.insert(0, str(Path(__file__).resolve().parent))
from algorithms.ccc.ETC_and_CCC import CCC_calculation  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CPU = jax.devices("cpu")[0]

# ---- settings (configs/base.yaml, configs/algorithms/ccc.yaml, configs/no_demean/*_sweep.yaml) ----
GRID = {"beta": (0.25, 2.25, 6), "K": (1.0, 2.6, 6), "mu": (0.5, 2.5, 6)}
SMOKE_GRID = {"beta": (0.5, 1.5, 2), "K": (1.0, 2.0, 2), "mu": (0.5, 2.0, 2)}
SIM = {
    "tau": (0.0, 150.0, 1500),
    "mean_init": (1.0, 0.0, -1.3, 0.0),
    "sigma_init": (0.25, 0.25, 0.25, 0.25),
    "q1": 0.1,
    "q2": 0.1,
    "beta2": 0.0,
    "n_realisations": 40,
    "seed": 0,
    "realisation_block": 8,
}
CCC = {"past": 640, "present": 64, "jump": 200, "bins": 8, "tolerance": 1.0e-6}
SWEEPS = {
    # 0.1 is the narrow grid itself: recomputed on the GPU so each sweep comes from one device, and as a
    # full-grid comparison with the stored CPU CCC (GPU and CPU differ slightly for some realisations)
    "noise": ("qs", ["0.01", "0.03", "0.1", "0.3", "1.0"], lambda v: {"q1": float(v), "q2": float(v)}),
    "dt": (
        "dts",
        ["0.05", "0.1", "0.2", "0.4"],
        lambda v: {
            "tau": {
                "0.05": (0.0, 150.0, 3001),
                "0.1": (0.0, 150.0, 1500),
                "0.2": (0.0, 150.0, 751),
                "0.4": (0.0, 150.0, 376),
            }[v]
        },
    ),
}
SOURCE, TARGET = 2, 1  # x2 -> v1 in the state order (x1, v1, x2, v2)
Settings = tuple[int, int, int, int, float]


# ---- copied from src/lkif_rank_causal_bench/oscillator/model.py and grid.py (code unchanged) ----
def make_system_matrix(
    beta: float | jax.Array, K: float | jax.Array, mu: float | jax.Array, beta2: float | jax.Array = 0.0
) -> jax.Array:
    """Drift matrix A of the driven oscillator (omega_0 = 1) and its driver (frequency K)."""
    return jnp.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [-1.0, -beta, -mu * K**2, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, -(K**2), -beta2],
        ]
    )


def noise_covariance(q1: float = 0.0, q2: float = 0.0) -> jax.Array:
    """Diffusion matrix G = B B^T with white noise on the two velocities only."""
    return jnp.diag(jnp.asarray([0.0, q1, 0.0, q2]))


def params_tensor(grid: dict[str, tuple[float, float, int]]) -> jax.Array:
    """Grid of (beta, K, mu) points, shape (n_beta, n_K, n_mu, 3), ij indexing."""
    beta = jnp.linspace(*grid["beta"])
    K = jnp.linspace(*grid["K"])
    mu = jnp.linspace(*grid["mu"])
    return jnp.stack(jnp.meshgrid(beta, K, mu, indexing="ij"), axis=-1)


# ---- copied from src/lkif_rank_causal_bench/oscillator/sampler.py (code unchanged, comments trimmed) ----
def propagator(A: jax.Array, G: jax.Array, dt: float) -> tuple[jax.Array, jax.Array]:
    """One-step propagator P = exp(A dt) and noise covariance Q (Van Loan)."""
    n = A.shape[0]
    M = jnp.block([[A, G], [jnp.zeros((n, n)), -A.T]]) * dt
    E = jax.scipy.linalg.expm(M)
    P = E[:n, :n]
    Q = E[:n, n:] @ P.T
    return P, 0.5 * (Q + Q.T)  # symmetrise away round-off


def psd_sqrt(M: jax.Array) -> jax.Array:
    """Symmetric square root of a PSD matrix, safe when it is rank deficient."""
    w, V = jnp.linalg.eigh(0.5 * (M + M.T))
    return V * jnp.sqrt(jnp.clip(w, 0.0, None))[None, :]


def discrete_lyapunov(P: jax.Array, Q: jax.Array, n_doublings: int = 32) -> jax.Array:
    """Solve S = P S P^T + Q by repeated squaring (needs a stable P)."""

    def body(carry: tuple[jax.Array, jax.Array], _: None) -> tuple[tuple[jax.Array, jax.Array], None]:
        """One doubling step of the Lyapunov iteration."""
        S, M = carry
        return (M @ S @ M.T + S, M @ M), None

    (S, _), _ = jax.lax.scan(body, (Q, P), None, length=n_doublings)
    return 0.5 * (S + S.T)


def point_matrices(
    params: jax.Array, G: jax.Array, beta2: float, dt: float, stationary_init: bool
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Per-point P, sqrt(Q) and sqrt(stationary covariance), shared by all realisations."""
    A = make_system_matrix(params[0], params[1], params[2], beta2)
    P, Q = propagator(A, G, dt)
    L = psd_sqrt(Q)
    L0 = psd_sqrt(discrete_lyapunov(P, Q)) if stationary_init else jnp.zeros((4, 4))
    return P, L, L0


def sample_trajectory(
    P: jax.Array,
    L: jax.Array,
    L0: jax.Array,
    key: jax.Array,
    tau_num: int,
    mean_init: tuple[float, ...],
    sigma_init: tuple[float, ...],
    stationary_init: bool,
    burn_in: int,
) -> jax.Array:
    """One realisation of shape (tau_num, 4) from precomputed point matrices."""
    key_init, key_noise = jax.random.split(key)

    if stationary_init:
        x0 = L0 @ jax.random.normal(key_init, (4,))
    else:
        x0 = jnp.asarray(mean_init) + jnp.asarray(sigma_init) * jax.random.normal(key_init, (4,))

    noise = jax.random.normal(key_noise, (burn_in + tau_num - 1, 4))

    def step(x: jax.Array, w: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Advance one step and keep the new state."""
        x_next = P @ x + L @ w
        return x_next, x_next

    def step_discard(x: jax.Array, w: jax.Array) -> tuple[jax.Array, None]:
        """Advance one step without stacking the state (burn-in)."""
        return P @ x + L @ w, None

    x0, _ = jax.lax.scan(step_discard, x0, noise[:burn_in])
    _, xs = jax.lax.scan(step, x0, noise[burn_in:])
    return jnp.concatenate([x0[None, :], xs], axis=0)


@partial(jax.jit, static_argnums=(2, 3, 4, 6, 7, 8))
def sample_block(
    params: jax.Array,
    keys: jax.Array,
    tau_init: tuple[float, float, int],
    mean_init: tuple[float, ...],
    sigma_init: tuple[float, ...],
    G: jax.Array,
    beta2: float,
    stationary_init: bool,
    burn_in: int,
) -> jax.Array:
    """Realisations for one block of keys, shape (n_keys, n_beta, n_K, n_mu, tau_num, 4)."""
    tau_start, tau_end, tau_num = tau_init
    dt = (tau_end - tau_start) / (tau_num - 1)

    def mats(p: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Point matrices for one (beta, K, mu)."""
        return point_matrices(p, G, beta2, dt, stationary_init)

    P, L, L0 = jax.vmap(jax.vmap(jax.vmap(mats)))(params)

    def one(P_: jax.Array, L_: jax.Array, L0_: jax.Array, k: jax.Array) -> jax.Array:
        """One trajectory at one point."""
        return sample_trajectory(P_, L_, L0_, k, tau_num, mean_init, sigma_init, stationary_init, burn_in)

    f = jax.vmap(one, in_axes=(0, 0, 0, 0))  # over n_mu
    f = jax.vmap(f, in_axes=(0, 0, 0, 0))  # over n_K
    f = jax.vmap(f, in_axes=(0, 0, 0, 0))  # over n_beta
    f = jax.vmap(f, in_axes=(None, None, None, 0))  # over realisations
    return f(P, L, L0, keys)


def to_estimator_layout(samples: jax.Array) -> jax.Array:
    """Reshape (R, b, K, m, T, V) samples to the estimator layout (b*K*m, R, V, T)."""
    X = jnp.transpose(samples, (1, 2, 3, 0, 5, 4))
    n_b, n_K, n_mu, R, V, T = X.shape
    return X.reshape(n_b * n_K * n_mu, R, V, T)


def sample_grid(grid: dict, sim: dict) -> np.ndarray:
    """All realisations at every grid point, (n_grid, R, 4, n_time) float64; sample_grid of sampler.py, on the CPU."""
    with jax.default_device(CPU):
        params = params_tensor(grid)
        R = sim["n_realisations"]
        keys = jax.random.split(jax.random.key(sim["seed"]), (R, *params.shape[:-1]))
        G = jnp.asarray(noise_covariance(sim["q1"], sim["q2"]))
        static = (
            tuple(sim["tau"]),
            tuple(float(m) for m in sim["mean_init"]),
            tuple(float(s) for s in sim["sigma_init"]),
        )
        parts = []
        for i in range(0, R, sim["realisation_block"]):
            block = sample_block(
                params, keys[i : i + sim["realisation_block"]], *static, G, float(sim["beta2"]), False, 0
            )
            parts.append(np.asarray(to_estimator_layout(block), dtype=np.float64))
            del block
    return np.concatenate(parts, axis=1)


# ---- CCC on the GPUs ----
_compiled: dict[Settings, object] = {}


def accelerators() -> list:
    """Every visible GPU, or the CPU when there is none (for testing the script)."""
    try:
        return jax.devices("gpu")
    except RuntimeError:
        return [CPU]


def ccc_settings(dt: float, windows: str) -> Settings:
    """(past, present, jump, bins, tolerance), scaled to the sampling interval when windows == 'time'."""
    past, present, jump = CCC["past"], CCC["present"], CCC["jump"]
    if windows == "time":
        past, present, jump = (int(round(v * 0.1 / dt)) for v in (past, present, jump))
    return past, present, jump, CCC["bins"], CCC["tolerance"]


def compiled(settings: Settings):  # noqa: ANN201
    """The same vmapped CCC call as causal_algorithms/ccc.py (ccc_chunk)."""
    if settings not in _compiled:
        past, present, jump, bins, tol = settings
        _compiled[settings] = jax.jit(
            jax.vmap(lambda d: CCC_calculation(d, (past, present, jump), (bins, bins), tol)[0])
        )
    return _compiled[settings]


def ccc_items(items: np.ndarray, settings: Settings, devices: list, batch: int) -> tuple[np.ndarray, int]:
    """CCC of each (cause, effect) row pair, items (n, 2, T) float32; `batch` per device per call, halved on OOM."""
    fn = compiled(settings)
    out = np.empty(len(items), np.float32)
    start = 0
    while start < len(items):
        try:
            running = []
            for k, dev in enumerate(devices):  # one batch per device; the calls run concurrently
                s = start + k * batch
                if s >= len(items):
                    break
                x = items[s : s + batch]
                n = len(x)
                if n < batch:  # pad so every call has the same shape (no recompilation)
                    x = np.concatenate([x, np.repeat(x[-1:], batch - n, axis=0)])
                running.append((s, n, fn(jax.device_put(x, dev))))  # type: ignore[operator]
            for s, n, y in running:
                out[s : s + n] = np.asarray(y)[:n]
            start += batch * len(devices)
        except Exception as e:  # noqa: BLE001  (XlaRuntimeError on out-of-memory)
            if "RESOURCE_EXHAUSTED" not in str(e) or batch == 1:
                raise
            batch //= 2
            print(f"    out of device memory: batch per device -> {batch}", flush=True)
    return out, batch


# adapted from src/lkif_rank_causal_bench/causal_algorithms/ccc.py: rank_transform, copied unchanged so the
# script stays standalone
def rank_transform(pairs: np.ndarray) -> np.ndarray:
    """Map each series to its empirical CDF, so equal-width bins become equal-frequency."""
    from scipy.stats import rankdata

    ranks = rankdata(pairs, axis=-1)  # [n, 2, T] -> [n, 2, T] ranks 1..T, ties averaged
    return (ranks / pairs.shape[-1]).astype(pairs.dtype)  # ranks -> (0, 1]


def pair_items(X: np.ndarray, rank: bool = False) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Forward (x2, v1) and reverse (v1, x2) items, cause first, float32 as causal_algorithms/ccc.py."""
    P = np.asarray(X[:, :, [SOURCE, TARGET]], dtype=np.float32)
    if rank:
        P = rank_transform(P)  # [n, R, 2, T] -> same shape, values in (0, 1]
    n, R, _, T = P.shape
    return P.reshape(n * R, 2, T), P[:, :, [1, 0]].reshape(n * R, 2, T), n, R


def check(batches: list[int], n_items: int | None) -> None:
    """Sampler against the stored narrow-grid samples; GPU CCC against stored CPU CCC; timing per batch size."""
    devices = accelerators()
    print(f"devices: {devices}", flush=True)
    stored = np.load(HERE / "default_grid_samples.npy", mmap_mode="r")
    ref = np.load(HERE / "ccc_reference.npz")
    pts = ref["points"]
    X = sample_grid(GRID, SIM)
    d = np.abs(X[pts].astype(stored.dtype) - stored[pts])  # the stored file is float32 (CCC's input precision)
    print(
        f"sampler: max |regenerated - stored| at 8 points, in {stored.dtype}: {d.max():.1e} "
        f"(scale {np.abs(stored[pts]).max():.1f})",
        flush=True,
    )
    del X
    fwd, rev, _, _ = pair_items(np.asarray(stored[pts]))
    want_f, want_r = ref["fwd"].ravel(), ref["rev"].ravel()
    if n_items is not None:
        fwd, rev, want_f, want_r = fwd[:n_items], rev[:n_items], want_f[:n_items], want_r[:n_items]
    settings = ccc_settings(0.1, "samples")
    fn = compiled(settings)
    print(f"CCC {settings}; timing on {devices[0]} (first call includes compilation)", flush=True)
    for B in batches:
        x = jax.device_put(np.resize(fwd, (B, *fwd.shape[1:])), devices[0])
        try:
            t0 = time.time()
            np.asarray(fn(x))  # type: ignore[operator]
            t1 = time.time()
            np.asarray(fn(x))  # type: ignore[operator]
            t2 = time.time()
        except Exception as e:  # noqa: BLE001
            print(f"  batch {B:6d}: failed ({str(e).splitlines()[0][:100]})", flush=True)
            break
        print(
            f"  batch {B:6d}: first {t1 - t0:7.1f} s, second {t2 - t1:7.2f} s = {1000 * (t2 - t1) / B:8.2f} ms/item",
            flush=True,
        )
    got_f, _ = ccc_items(fwd, settings, devices, min(64, len(fwd)))
    got_r, _ = ccc_items(rev, settings, devices, min(64, len(rev)))
    for name, got, want in (("forward", got_f, want_f), ("reverse", got_r, want_r)):
        diff = np.abs(got - want)
        print(
            f"CCC {name}: {len(diff)} items vs stored CPU CCC: max |diff| {diff.max():.2e}, "
            f"items differing > 1e-6: {int(np.sum(diff > 1e-6))}",
            flush=True,
        )


def run(windows: str, batch: int, smoke: bool, rank: bool = False) -> None:
    """CCC both directions for every value of the noise and dt sweeps, on ranks if asked; saves after each value."""
    devices = accelerators()
    print(f"devices: {devices}; windows fixed in {windows}; batch {batch} per device; rank {rank}", flush=True)
    OUT.mkdir(exist_ok=True)
    grid = SMOKE_GRID if smoke else GRID
    for sweep, (index_key, labels, change) in SWEEPS.items():
        path = OUT / f"exp_{sweep}_ccc{'_rank' if rank else ''}{'_smoke' if smoke else ''}.npz"
        saved = {k: v for k, v in np.load(path).items() if "/" in k} if path.exists() else {}
        for label in labels:
            if f"{label}/ccc" in saved:
                print(f"{sweep} {label}: already saved, skipped", flush=True)
                continue
            sim = {**SIM, **change(label), **({"n_realisations": 2} if smoke else {})}
            t_start, t_end, n_t = sim["tau"]
            settings = ccc_settings((t_end - t_start) / (n_t - 1), windows)
            if settings[0] + settings[1] > n_t:
                print(
                    f"{sweep} {label}: windows {settings[:3]} longer than the {n_t}-sample record, skipped", flush=True
                )
                continue
            t0 = time.time()
            X = sample_grid(grid, sim)
            fwd_items, rev_items, n, R = pair_items(X, rank)
            print(f"{sweep} {label}: windows {settings[:3]}, {2 * n * R} CCC calls", flush=True)
            fwd, batch = ccc_items(fwd_items, settings, devices, batch)
            rev, batch = ccc_items(rev_items, settings, devices, batch)
            fwd, rev = fwd.reshape(n, R), rev.reshape(n, R)
            shape = tuple(int(grid[a][2]) for a in ("beta", "K", "mu"))
            saved.update(
                {
                    f"{label}/ccc": fwd.mean(axis=1).reshape(shape),
                    f"{label}/ccc_reverse": rev.mean(axis=1).reshape(shape),
                    f"{label}/ccc_per_realisation": fwd,
                    f"{label}/ccc_reverse_per_realisation": rev,
                    f"{label}/ccc_settings": np.array(settings),
                    f"{label}/sample_fingerprint": X.sum(axis=(1, 3)),  # (n_points, 4)
                }
            )
            np.savez_compressed(
                path, **{index_key: np.array(labels, dtype=float), "windows": np.array(windows), **saved}
            )
            print(
                f"{sweep} {label}: saved after {time.time() - t0:.0f} s; median forward {np.median(fwd):+.4f}, "
                f"reverse > forward at {np.mean(rev.mean(1) > fwd.mean(1)):.0%} of points",
                flush=True,
            )
    print("CCC sweeps done", flush=True)


def main() -> None:
    """Parse arguments and run the check or the sweeps."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--batches", type=int, nargs="+", default=[32, 256, 1024, 4096])
    c.add_argument("--items", type=int, default=None, help="compare only the first N items (quick test)")
    r = sub.add_parser("run")
    r.add_argument("--windows", choices=["time", "samples"], default="time")
    r.add_argument("--batch", type=int, default=1024, help="(point, realisation) pairs per GPU per call")
    r.add_argument("--smoke", action="store_true", help="8-point grid, 2 realisations; writes *_smoke.npz")
    r.add_argument("--rank", action="store_true", help="CCC on rank-transformed series; writes *_ccc_rank*.npz")
    a = ap.parse_args()
    if a.cmd == "check":
        check(a.batches, a.items)
    else:
        run(a.windows, a.batch, a.smoke, a.rank)


if __name__ == "__main__":
    main()
