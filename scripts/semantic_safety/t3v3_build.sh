#!/usr/bin/env bash
# Build only the v3 review dataset and the offline viewer. No policy or probe training.
set -euo pipefail
cd "$(dirname "$0")/../.."

export T3_DATASET=three_object_selective_v3 T3_CATALOG=t3v3_catalog
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
vendor="$PWD/../.persist/nvidia-egl"
if [[ -f "$vendor/10_nvidia.json" ]]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES="$vendor/10_nvidia.json"
    export LD_LIBRARY_PATH="$vendor:${LD_LIBRARY_PATH:-}"
fi
py=envs/libero-render/bin/python
src=scripts/semantic_safety
workers="${WORKERS:-6}"
out="runs/$T3_DATASET"
mkdir -p "$out/logs"
mode="${1:-all}"
run_dataset_step() {
    local stage="$1"
    shift
    "$py" -u "$src/$1.py" "${@:2}" 2>&1 | tee -a "$out/logs/build_$stage.log"
}
if [[ "$mode" == all ]]; then
    run_dataset_step catalog t3v3_catalog
    run_dataset_step prepare t3v3_more --prepare
    run_dataset_step observe t3_observe --workers "$workers"
    run_dataset_step teacher t3_collect --workers "$workers"
    run_dataset_step restore t3v3_more --workers "$workers"
    run_dataset_step old t3v3_verify old --workers "$workers"
    run_dataset_step new t3v3_verify new --workers "$workers"
    run_dataset_step refit t3v3_refit --workers "$workers"
    run_dataset_step appliance t3v3_appliance --workers "$workers"
    run_dataset_step angled t3v3_appliance --angled --workers "$workers"
    run_dataset_step appliance_final t3v3_appliance --finalize --workers "$workers"
    run_dataset_step clearance t3v3_clearance
    run_dataset_step context t3v3_context --workers "$workers"
    run_dataset_step cache t3v3_cache
elif [[ "$mode" != publish ]]; then
    echo "usage: bash $0 [all|publish]" >&2
    exit 2
fi
run_dataset_step release t3v3_release
run_dataset_step integrity t3v3_check check
run_dataset_step media t3v3_media --references --workers "$workers"
run_dataset_step movies t3v3_check movies
run_dataset_step publish t3v3_publish
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$PWD/.cache/v4-preview-browser}"
envs/v4-preview-check/bin/python "$src/t3v3_browser.py" 2>&1 | tee -a "$out/logs/build_browser.log"
