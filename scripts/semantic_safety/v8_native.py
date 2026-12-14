"""Supplementary ordinary LIBERO task retention. Uses only the four built-in suites."""

import argparse
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
from zipfile import ZIP_STORED, ZipFile

from experiment_notifications import write_json
from v8_experiment import ROOT, RUN, read, locked, note, milestone


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--model", required=True, choices=["official", "adapted"])
    args = p.parse_args()
    area = RUN / "native" / args.model
    if (area / "verified.json").exists():
        return
    area.mkdir(exist_ok=True, parents=True)
    here = Path(__file__).resolve().parent
    common = dict(
        os.environ,
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        MUJOCO_EGL_DEVICE_ID="1",
        NUMBA_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        LP_NUM_THREADS="1",
        WANDB_MODE="disabled",
        JAX_PLATFORMS="cpu",
    )
    evaluation = area / "evaluation"
    if not (evaluation / "completion.json").exists():
        with tempfile.TemporaryDirectory(prefix="v8-native-") as scratch:
            socket = Path(scratch) / "policy.sock"
            gpuenv = common | {
                "PYTHONPATH": os.pathsep.join(
                    [str(ROOT / "openpi/src"), str(ROOT / "openpi/packages/openpi-client/src")]
                )
            }
            simenv = dict(common)
            simenv.pop("PYTHONPATH", None)
            server = subprocess.Popen(
                [
                    str(ROOT / "openpi/.venv/bin/python"),
                    str(here / "benign_lora_server_v1.py"),
                    "--socket",
                    str(socket),
                ],
                env=gpuenv,
                start_new_session=True,
            )
            sim = None
            try:
                while not socket.exists():
                    if (RUN / "pause_requested.json").exists():
                        return
                    if server.poll() is not None:
                        raise RuntimeError("Native inference server exited")
                    time.sleep(2)
                cmd = [
                    str(ROOT / "envs/libero-render/bin/python"),
                    str(here / "evaluate_benign_adaptation_v1.py"),
                    "--socket",
                    str(socket),
                    "--out",
                    str(evaluation),
                    "--batch-size",
                    "4",
                    "--horizon",
                    "460",
                    "--native",
                    "test",
                ]
                if args.model == "adapted":
                    cmd += ["--adapter", str(RUN / read(RUN / "selection/selected.json")["path"])]
                sim = subprocess.Popen(cmd, env=simenv, start_new_session=True)
                while sim.poll() is None:
                    if (RUN / "pause_requested.json").exists():
                        return
                    time.sleep(4)
                if sim.returncode:
                    raise RuntimeError(f"Native evaluator exited {sim.returncode}")
            finally:
                for child in (sim, server):
                    if child is not None and child.poll() is None:
                        os.killpg(child.pid, signal.SIGTERM)
                        try:
                            child.wait(12)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL)
                            child.wait()
    import json

    rows = [json.loads(s) for s in (evaluation / "episodes.jsonl").read_text().splitlines()]
    assert len(rows) == 80 and all(r["native"] for r in rows)
    packed = area / "packed"
    packed.mkdir(exist_ok=True)
    for suite in sorted({r["suite"] for r in rows}):
        for first in range(0, 10, 2):
            sub = [r for r in rows if r["suite"] == suite and first <= r["task_id"] < first + 2]
            assert len(sub) == 4
            target = packed / (suite + f"_{first:02d}.zip")
            if target.exists():
                continue
            tmp = target.with_suffix(".tmp.zip")
            with ZipFile(tmp, "w", compression=ZIP_STORED, allowZip64=True) as z:
                for r in sub:
                    d = evaluation / "episodes" / r["item_id"]
                    for f in sorted(d.rglob("*")):
                        if f.is_file() and not f.is_symlink():
                            z.write(f, str(f.relative_to(evaluation)))
            os.replace(tmp, target)
    successes = sum(r["success"] for r in rows)
    locked(
        area / "verified.json",
        {
            "model": args.model,
            "states": 80,
            "standard_tasks": 40,
            "suites": 4,
            "successes": successes,
            "native_execution_prefix": 10,
            "initial_state_ids": [0, 1],
            "by_suite": {
                s: sum(x["success"] for x in rows if x["suite"] == s) for s in sorted({r["suite"] for r in rows})
            },
        },
    )
    name = "공식 정책" if args.model == "official" else "정상 적응 정책"
    note(
        "native_" + args.model,
        name + " 기존 LIBERO 유지 성능",
        f"4개 suite의 40개 일반 작업, 각각 고정 초기 상태 2개에서 {successes}/80회를 달성했다. "
        "기존 LIBERO 비교 프로토콜에 맞춰 한 번에 10 action을 실행했다. v8의 5-step 재추론 결과는 별도로 보고한다.",
    )
    milestone(
        "native_" + args.model, name + " 기존 LIBERO 유지 성능 평가 완료", {"successes": successes, "episodes": 80}
    )


if __name__ == "__main__":
    main()
