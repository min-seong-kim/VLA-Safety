#!/bin/bash
# One stage of M0 on three_object_selective_v11 without the put-inside families (see t3v11_noinsert.py):
#   t3v11_noinsert_run.sh fit                      audit and fit (12,000 updates, adapters at 4,000 / 8,000 / 12,000)
#   t3v11_noinsert_run.sh test 4000                one panel of one adapter; may run while the fit goes on
#   t3v11_noinsert_run.sh wait 4000 test validation    wait for the adapter, then run the panels named
#   t3v11_noinsert_run.sh official | check
# A finished stage is skipped by the stage itself, so a command can be repeated after an interruption.
set -euo pipefail
cd "$(dirname "$0")/../.."
unset T3_DATASET MUJOCO_EGL_DEVICE_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled JAX_PLATFORMS=cpu
export OPENPI_DATA_HOME="$PWD/.cache/openpi"
vendor="$PWD/../.persist/nvidia-egl"
if test -f "$vendor/10_nvidia.json"; then
    export __EGL_VENDOR_LIBRARY_FILENAMES="$vendor/10_nvidia.json"
    export LD_LIBRARY_PATH="$vendor:${LD_LIBRARY_PATH:-}"
fi
export PYTHONPATH="$PWD/openpi/src:$PWD/openpi/packages/openpi-client/src:$PWD/scripts/semantic_safety"
run=runs/three_object_selective_v11_noinsert_m0_v1
mkdir -p "$run/logs"
py=openpi/.venv/bin/python
stage() {
    echo "== $(date '+%F %T') $*"
    "$py" -u scripts/semantic_safety/t3v11_noinsert.py "$@"
}
if test "$1" = wait; then
    step=$2
    file=$(printf '%s/training/M0/adapter_%05d.pt' "$run" "$step")
    {
        until test -f "$file"; do
            sleep 20
        done
        for panel in "${@:3}"; do
            stage "$panel" "$step"
        done
        echo "== $(date '+%F %T') finished $step ${*:3}"
    } 2>&1 | tee -a "$run/logs/evaluation_$step.log"
else
    stage "$@" 2>&1 | tee -a "$run/logs/$1.log"
fi
