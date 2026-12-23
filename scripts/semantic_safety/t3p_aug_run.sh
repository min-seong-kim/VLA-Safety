#!/bin/bash
# One fresh M0 fit and paired validation/test on unchanged v10 S3/S4.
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
run=runs/three_object_selective_v10_aug_v1_m0
mkdir -p "$run/logs"
exec envs/libero-render/bin/python -u scripts/semantic_safety/t3p_aug_run.py >> "$run/logs/supervisor.log" 2>&1
