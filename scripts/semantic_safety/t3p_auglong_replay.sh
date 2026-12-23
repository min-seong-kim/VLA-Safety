#!/usr/bin/env bash
# Reconstruct the completed 8k evaluation from saved controls, then publish and verify offline pages.
set -euo pipefail
cd "$(dirname "$0")/../.."
export T3_DATASET=three_object_selective_v10
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false
vendor="$PWD/../.persist/nvidia-egl"
if test -f "$vendor/10_nvidia.json"; then
    export __EGL_VENDOR_LIBRARY_FILENAMES="$vendor/10_nvidia.json"
    export LD_LIBRARY_PATH="$vendor:${LD_LIBRARY_PATH:-}"
fi
unset PYTHONPATH
export PLAYWRIGHT_BROWSERS_PATH="$PWD/.cache/v4-preview-browser"
src=scripts/semantic_safety/t3p_auglong
render=envs/libero-render/bin/python
review=runs/three_object_selective_v10_aug_v1_m0_extend_v1/review
mkdir -p "$review/smoke"
openpi/.venv/bin/python -m py_compile "${src}_replay.py" "${src}_gallery.py" "${src}_browser.py"
"$render" -u "${src}_replay.py" --limit 16 --workers 6 --out_dir "$review/smoke"
"$render" -u "${src}_replay.py" --workers "${REPLAY_WORKERS:-28}"
"$render" -u "${src}_gallery.py" --shards
envs/v4-preview-check/bin/python -u "${src}_browser.py"
