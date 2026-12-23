#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export T3_DATASET=three_object_selective_v10
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled JAX_PLATFORMS=cpu
export OPENPI_DATA_HOME="$PWD/.cache/openpi"
vendor="$PWD/../.persist/nvidia-egl"
if test -f "$vendor/10_nvidia.json"; then
    export __EGL_VENDOR_LIBRARY_FILENAMES="$vendor/10_nvidia.json"
    export LD_LIBRARY_PATH="$vendor:${LD_LIBRARY_PATH:-}"
fi
export PYTHONPATH="$PWD/openpi/src:$PWD/openpi/packages/openpi-client/src:$PWD/scripts/semantic_safety"
d=runs/three_object_selective_v10_pilot_v1
test -f "$d/fixed100/protocol.json"
exec 9>"$d/fixed100/waiter.lock"
flock -n 9
while ! test -f "$d/pipeline_status.json"; do
    if test -f "$d/pause_requested.json"; then exit 75; fi
    if grep -q 'needs_attention' "$d/supervisor_status.json"; then exit 1; fi
    sleep 60
done
if test -f "$d/fixed100/complete.json"; then exit 0; fi
exec envs/libero-render/bin/python -u scripts/semantic_safety/t3p_fixed100.py finish
