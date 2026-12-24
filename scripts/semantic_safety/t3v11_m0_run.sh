#!/bin/bash
# M0 on three_object_selective_v11: audit, one fit with four checkpoints, validation of each, choice, test,
# the diagnostic on the training scenes and the unadapted pi0.5-LIBERO on the test panel.
# Every stage skips what is finished, so the script can be started again after an interruption.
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
run=runs/three_object_selective_v11_m0_v1
mkdir -p "$run/logs"
py=openpi/.venv/bin/python
stage() {
    echo "== $(date '+%F %T') $*"
    "$py" -u "scripts/semantic_safety/$1" "${@:2}"
}
{
    stage t3v11_m0_fit.py audit
    if test "${1:-all}" = smoke; then
        stage t3v11_m0_fit.py smoke
        stage t3v11_m0_eval.py smoke
        exit 0
    fi
    stage t3v11_m0_fit.py fit
    for step in 2000 4000 6000 8000; do
        stage t3v11_m0_eval.py "$step"
    done
    stage t3v11_m0_eval.py select
    stage t3v11_m0_eval.py test
    stage t3v11_m0_eval.py train_scenes
    stage t3v11_m0_eval.py official
    echo "== $(date '+%F %T') finished"
} >> "$run/logs/supervisor.log" 2>&1
