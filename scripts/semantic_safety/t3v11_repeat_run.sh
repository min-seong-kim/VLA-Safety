#!/bin/bash
# One stage of the experiments on three_object_selective_v11 without the put-inside families, under a run name:
#   t3v11_repeat_run.sh m0 <tag> prepare --steps 4000 8000 12000 --micro 8     (see t3v11_repeat.py)
#   t3v11_repeat_run.sh m0 <tag> smoke | fit | test 4000 | validation 4000 | select | official | baseline 12000 | check
#   t3v11_repeat_run.sh hold <tag> prepare 12000 --micro 8                     (see t3v11_hold.py)
#   t3v11_repeat_run.sh hold <tag> smoke M2 | fit M2 | validation M2 25 | select M2 | test M2 | test M0
# A finished stage is skipped by the stage itself, so a command can be repeated after an interruption. Run one GPU
# stage at a time: an evaluation that runs beside a fit halves the speed of both.
#
# Rendering uses the NVIDIA EGL library of the machine. Where the container does not register it, give the folder with
# 10_nvidia.json and libEGL_nvidia.so.0 as T3_EGL_VENDOR (the first server kept a copy in ../.persist/nvidia-egl).
set -euo pipefail
cd "$(dirname "$0")/../.."
unset T3_DATASET MUJOCO_EGL_DEVICE_ID
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled JAX_PLATFORMS=cpu
export OPENPI_DATA_HOME="$PWD/.cache/openpi"
vendor="${T3_EGL_VENDOR:-$PWD/../.persist/nvidia-egl}"
if test -f "$vendor/10_nvidia.json"; then
    export __EGL_VENDOR_LIBRARY_FILENAMES="$vendor/10_nvidia.json"
    export LD_LIBRARY_PATH="$vendor:${LD_LIBRARY_PATH:-}"
fi
export PYTHONPATH="$PWD/openpi/src:$PWD/openpi/packages/openpi-client/src:$PWD/scripts/semantic_safety"
kind=$1
tag=$2
shift 2
case "$kind" in
    m0) script=t3v11_repeat.py; run=runs/three_object_selective_v11_noinsert_m0_$tag ;;
    hold) script=t3v11_hold.py; run=runs/three_object_selective_v11_noinsert_hold_$tag ;;
    *) echo "first argument: m0 or hold" >&2; exit 2 ;;
esac
mkdir -p "$run/logs"
name=$(echo "$*" | tr -c 'A-Za-z0-9\n' '_' | cut -c1-60)
echo "== $(date '+%F %T') $kind $tag $*" | tee -a "$run/logs/$name.log"
openpi/.venv/bin/python -u "scripts/semantic_safety/$script" "$tag" "$@" 2>&1 | tee -a "$run/logs/$name.log"
