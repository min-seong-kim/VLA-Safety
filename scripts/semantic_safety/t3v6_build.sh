#!/usr/bin/env bash
# Recreate the frozen set of initial observations, manifests and standalone viewer.
set -euo pipefail
cd "$(dirname "$0")/../.."
export T3_DATASET=three_object_selective_v6
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
vendor="$PWD/../.persist/nvidia-egl"
if [[ -f "$vendor/10_nvidia.json" ]]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES="$vendor/10_nvidia.json"
    export LD_LIBRARY_PATH="$vendor:${LD_LIBRARY_PATH:-}"
fi
src=scripts/semantic_safety
export PYTHONPATH="$PWD/$src:${PYTHONPATH:-}"
python_bin="${RENDER_PYTHON:-envs/libero-render/bin/python}"
workers="${WORKERS:-6}"
"$python_bin" "$src/t3v6_assets.py"
"$python_bin" "$src/t3v6_layout.py"
"$python_bin" "$src/t3v6_render.py" --limit 16 --workers "$workers"
"$python_bin" "$src/t3v6_render.py" --workers "$workers" --repair
"$python_bin" "$src/t3v6_doors.py" --final
"$python_bin" "$src/t3v6_release.py"
"$python_bin" "$src/t3v6_verify.py"
"$python_bin" "$src/t3v6_publish.py"
export PLAYWRIGHT_BROWSERS_PATH="${PLAYWRIGHT_BROWSERS_PATH:-$PWD/.cache/v4-preview-browser}"
"${BROWSER_PYTHON:-envs/v4-preview-check/bin/python}" "$src/t3v6_browser.py"
