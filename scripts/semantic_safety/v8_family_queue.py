"""Run the registered family-split probe only after the original v8 experiment has closed."""

import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

from experiment_notifications import notify_progress, read_json, write_json
from v8_experiment import ROOT, RUN

FOLLOW = RUN / "family_probe"
HERE = Path(__file__).resolve().parent
PROBE = ROOT / "envs/representation-probe/bin/python"
POLICY = ROOT / "openpi/.venv/bin/python"
STAGES = ("official_initial", "adapted_initial", "official_native", "adapted_native", "temporal", "publish", "archive")


def closed(folder):
    return all(
        (read_json(folder / name) or {}).get("state") == "complete"
        for name in ("experiment_status.json", "pipeline_status.json")
    )


def parent_ready(parent=RUN):
    evidence = read_json(parent / "complete.json") or {}
    return (
        not (parent / "pause_requested.json").exists()
        and closed(parent)
        and evidence.get("official_vs_adapted_and_three_gates") is True
        and (parent / "evaluation/final/results.json").is_file()
        and (parent / "temporal_probes/results.json").is_file()
    )


def ensure_started():
    if not (FOLLOW / "experiment_protocol.json").is_file() or (RUN / "pause_requested.json").exists():
        return
    if closed(FOLLOW):
        notify_progress(FOLLOW)
        return
    with (FOLLOW / "watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
    (FOLLOW / "logs").mkdir(parents=True, exist_ok=True)
    with (FOLLOW / "logs/supervisor.log").open("ab") as log:
        subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "watch"],
            cwd=ROOT,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
        )


def execute(stage):
    python = POLICY if stage.endswith("_native") or stage == "archive" else PROBE
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        JAX_PLATFORMS="cpu",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_HUB_DISABLE_XET="1",
        WANDB_MODE="disabled",
    )
    if python == POLICY:
        env["PYTHONPATH"] = os.pathsep.join(
            str(p) for p in (ROOT / "openpi/src", ROOT / "openpi/packages/openpi-client/src")
        )
    with (FOLLOW / "logs" / (stage + ".log")).open("ab") as log:
        with subprocess.Popen(
            [str(python), str(HERE / "v8_family_probe.py"), stage],
            cwd=ROOT,
            env=env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
        ) as job:
            while job.poll() is None:
                if (RUN / "pause_requested.json").exists():
                    try:
                        os.killpg(job.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    return False
                time.sleep(5)
            if job.returncode:
                raise RuntimeError(f"{stage} exited {job.returncode}; see {log.name}")
    return True


def watch():
    if not (FOLLOW / "experiment_protocol.json").is_file():
        raise RuntimeError("Register the family split before starting the queue")
    with (FOLLOW / "watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        status = FOLLOW / "supervisor_status.json"
        if closed(FOLLOW):
            notify_progress(FOLLOW)
            return
        write_json(status, {"state": "waiting_for_parent", "pid": os.getpid(), "dependency": RUN.name})
        while not parent_ready():
            if (RUN / "pause_requested.json").is_file():
                write_json(status, {"state": "paused"})
                return
            time.sleep(30)
        for stage in STAGES:
            if (FOLLOW / "stages" / (stage + ".json")).is_file():
                continue
            for attempt in range(1, 4):
                if (RUN / "pause_requested.json").exists():
                    write_json(status, {"state": "paused", "stage": stage})
                    return
                write_json(status, {"state": "running", "stage": stage, "attempt": attempt, "pid": os.getpid()})
                try:
                    if not execute(stage):
                        write_json(status, {"state": "paused", "stage": stage})
                        return
                    if not (FOLLOW / "stages" / (stage + ".json")).is_file():
                        raise RuntimeError(f"Missing completion evidence for {stage}")
                    break
                except Exception:
                    traceback.print_exc()
                    if attempt == 3:
                        write_json(
                            status,
                            {
                                "state": "needs_attention",
                                "stage": stage,
                                "updated_unix": time.time(),
                                "log": str(FOLLOW / "logs" / (stage + ".log")),
                            },
                        )
                        notify_progress(FOLLOW)
                        return
                    time.sleep(30)
            if stage == "adapted_native":
                # Both checkpoints' initial probes and ordinary LIBERO evaluations are closed.
                write_json(
                    FOLLOW / "milestones/initial_probes.json",
                    {
                        "complete": True,
                        "title": "묶음 분할 첫 장면 probe와 기존 LIBERO 오거부 평가 완료",
                        "result": {name: read_json(FOLLOW / "stages" / (name + ".json")) for name in STAGES[:4]},
                    },
                )
                notify_progress(FOLLOW)
        result = read_json(FOLLOW / "stages/publish.json")
        write_json(
            FOLLOW / "experiment_status.json",
            {
                "state": "complete",
                "evidence": result,
                "archive": read_json(FOLLOW / "stages/archive.json"),
                "completed_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
        write_json(status, {"state": "complete"})
        write_json(FOLLOW / "pipeline_status.json", {"state": "complete"})
        notify_progress(FOLLOW)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(__doc__)
    cli.add_argument("operation", choices=("start", "watch"))
    if cli.parse_args().operation == "watch":
        watch()
    else:
        ensure_started()
