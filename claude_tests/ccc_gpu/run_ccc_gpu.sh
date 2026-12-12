#!/usr/bin/env bash
# CCC for the noise and sampling-interval sweeps on the GPUs. Self-contained: needs only this folder.
#
#   bash run_ccc_gpu.sh setup            # once: venv in $W/venv-ccc-gpu with numpy + jax (CUDA)
#                                        #   CUDA=13 bash run_ccc_gpu.sh setup   if nvidia-smi shows CUDA 13.x
#   bash run_ccc_gpu.sh check            # ~5 min: sampler + GPU CCC vs stored CPU values, timing
#                                        #   (needs default_grid_samples.npy in this folder)
#   bash run_ccc_gpu.sh smoke            # whole path on an 8-point grid, 2 realisations
#   bash run_ccc_gpu.sh run --batch N    # both sweeps -> results/exp_noise_ccc.npz, results/exp_dt_ccc.npz
#
# Everything stays in this folder and $W (default /tmp/$USER-work); nothing is written to ~.
set -euo pipefail
cd "$(dirname "$0")"
W=${W:-/tmp/$USER-work}
VENV=${VENV:-$W/venv-ccc-gpu}
mkdir -p "$W/.cache"
export TMPDIR=$W XDG_CACHE_HOME=$W/.cache PIP_CACHE_DIR=$W/.cache/pip
unset JAX_PLATFORMS PYTHONPATH

cmd=${1:-}; shift || true
if [[ $cmd == setup ]]; then
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install --upgrade pip
    "$VENV/bin/pip" install numpy==2.4.6 scipy==1.17.1 "jax[cuda${CUDA:-12}]==0.10.1"
    "$VENV/bin/python" -c "import jax; print('JAX', jax.__version__, 'devices:', jax.devices())"
    exit 0
fi
[[ -x $VENV/bin/python ]] || { echo "no venv at $VENV: run 'bash run_ccc_gpu.sh setup' first"; exit 1; }
PY=$VENV/bin/python
case "$cmd" in
    check) $PY ccc_gpu_sweeps.py check "$@" ;;
    smoke) $PY ccc_gpu_sweeps.py run --smoke "$@" ;;
    run)   $PY ccc_gpu_sweeps.py run "$@" ;;
    *)     echo "usage: bash run_ccc_gpu.sh setup|check|smoke|run [options]"; exit 1 ;;
esac
