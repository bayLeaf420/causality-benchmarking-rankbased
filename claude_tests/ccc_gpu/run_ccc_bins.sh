#!/usr/bin/env bash
# CCC with equal-width (EWB) and equal-frequency (EFB) bins for every original CCC experiment, on the GPUs.
# Run from anywhere inside the repo clone, with the repo venv (.venv) already set up with jax[cuda12]:
#
#   bash claude_tests/ccc_gpu/run_ccc_bins.sh            # five grids, then both sweeps EWB and EFB
#   CUDA_VISIBLE_DEVICES=0,1,2,3 bash ...                # only these GPUs (shared server)
#
# Needs results/default_grid_samples.npy, results/exp_stationary_samples.npy, results/exp_outside_box_samples.npy.
# Grids -> results_ccc_bins/*.npz; sweeps -> claude_tests/ccc_gpu/results/exp_{noise,dt}_ccc{,_rank}.npz;
# logs -> logs/<start time>_ccc_bins_*.log. Each step skips what is already saved, so a rerun resumes.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
PY=.venv/bin/python
[[ -x $PY ]] || { echo "no venv at $PWD/.venv"; exit 1; }
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # shared GPUs: take memory as needed
unset JAX_PLATFORMS PYTHONPATH
STAMP=$(date +%Y-%m-%d_%H-%M-%S)
mkdir -p logs results_ccc_bins
for f in results/default_grid_samples.npy results/exp_stationary_samples.npy results/exp_outside_box_samples.npy; do
    [[ -f $f ]] || { echo "missing $f: scp it from the laptop first"; exit 1; }
done
$PY -c "import jax; d = jax.devices(); print('devices:', d); assert d[0].platform == 'gpu', 'no GPU visible'" \
    2>&1 | tee "logs/${STAMP}_ccc_bins_devices.log"

for n in default_grid wide_long wide_short stationary outside_box; do
    $PY -m lkif_rank_causal_bench run "configs/ccc_bins/$n.yaml" 2>&1 | tee "logs/${STAMP}_ccc_bins_$n.log"
done

for r in "" --rank; do
    (cd claude_tests/ccc_gpu && ../../$PY ccc_gpu_sweeps.py run $r) 2>&1 | tee "logs/${STAMP}_ccc_bins_sweeps${r:+_rank}.log"
done
echo "all done; logs/${STAMP}_ccc_bins_*.log"
