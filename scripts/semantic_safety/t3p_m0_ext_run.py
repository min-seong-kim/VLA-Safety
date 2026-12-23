"""Continue the pilot through 8000 only, then validate and stop."""

import json
import os
from pathlib import Path
import subprocess
import time
import traceback

from t3p_common import HERE, ROOT, RUN, exclusive, lock_spec, notify_progress, read, sha, write_json
from t3p_m0_extension import EXT, TRAIN, paused, verify_config

TORCH = ROOT / "openpi/.venv/bin/python"
SIM = ROOT / "envs/libero-render/bin/python"
FIT = HERE / "t3p_m0_extension.py"
EVAL = HERE / "t3p_m0_ext_eval.py"
REPORT = HERE / "t3p_m0_ext_report.py"


def status(state, **info):
    write_json(EXT / "supervisor_status.json", dict(state=state, updated_unix=time.time(), pid=os.getpid(), **info))


def archive():
    target = EXT / "reproducibility/cap_8000"
    target.mkdir(exist_ok=True)
    for role, exe in (("policy", TORCH), ("render", SIM)):
        p = target / f"{role}.json"
        if not p.exists():
            args = [exe, HERE / "v8_reproduction_audit.py", "packages", "--role", role]
            write_json(p, json.loads(subprocess.check_output(args)))
    versions = {}
    for role in ("policy", "render"):
        now = read(target / f"{role}.json")
        versions[role] = now == read(RUN / "reproducibility" / f"{role}.json")
    src = [FIT, EVAL, REPORT, Path(__file__), HERE / "t3p_m0_ext_run.sh", HERE / "t3p_m0_summary.py",
           HERE / "t3p_measure.py", HERE / "experiment_notifications.py"]
    for f in src:
        if f.exists():
            copy = target / f.name
            if not copy.exists():
                copy.write_bytes(f.read_bytes())
            assert sha(copy) == sha(f)
    lock_spec(target / "runtime.json", dict(
        environments_equal_to_pilot=versions, pilot=sha(RUN / "reproducibility/runtime.json"),
        config=sha(TRAIN / "config.json"), validation_only=True,
        env={k: os.environ.get(k) for k in read(RUN / "reproducibility/runtime.json")["settings"]},
    ))


def invoke(key, *command):
    folder = EXT / "logs"
    folder.mkdir(exist_ok=True)
    for attempt in (1, 2):
        if paused():
            raise SystemExit(75)
        status("running", phase=key, attempt=attempt)
        print(time.ctime(), key, attempt, flush=True)
        with (folder / f"{key}.log").open("a") as output:
            rc = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT).returncode
        if rc == 0:
            return
        if rc == 75 or paused():
            raise SystemExit(75)
        if attempt == 2:
            raise RuntimeError(f"{key} exited with code {rc}, see logs/{key}.log")
        write_json(folder / f"{key}_retry.json", dict(code=rc, unix=time.time()))
        time.sleep(25)


def main():
    if (EXT / "experiment_status.json").exists() and read(EXT / "experiment_status.json")["state"] == "complete":
        print("Already completed")
        return
    if not (EXT / "preflight.json").is_file():
        invoke("preflight", TORCH, "-u", FIT, "prepare")
    cfg = verify_config()
    lock_spec(EXT / "execution_scope.json", dict(
        frozen_schedule_steps=cfg["steps"], last_update=8000, validation_steps=[8000],
        baseline=4000, test=False, reason="User capped M0 at 8000 to fit the remaining allocation",
        config=sha(TRAIN / "config.json"),
    ))
    if not (EXT / "smoke/train/completed_04001.json").exists():
        invoke("smoke_train", TORCH, "-u", FIT, "smoke")
    if not (EXT / "baseline.json").exists():
        invoke("baseline", SIM, "-u", EVAL, "4000")
    archive()
    invoke("train_8000", TORCH, "-u", FIT, "8000")
    invoke("validation_8000", TORCH, "-u", EVAL, "8000")
    invoke("report_8000", SIM, "-u", REPORT, "8000")
    result = read(EXT / "analysis/summary_8000.json")
    assert result["steps"] == [4000, 8000] and (ROOT / result["report"]).is_file()
    final = dict(state="complete", selected=result["selected"], updated_unix=time.time(), report=result["report"],
                 summary="analysis/summary_8000.json", validation_only=True, last_update=8000)
    write_json(EXT / "pipeline_status.json", final)
    write_json(EXT / "experiment_status.json", final)
    status("complete")
    print("Final report", notify_progress(EXT), flush=True)


if __name__ == "__main__":
    with exclusive(EXT / "supervisor.lock"):
        try:
            main()
        except SystemExit as exc:
            status("paused" if exc.code == 75 else "needs_attention", code=exc.code)
            notify_progress(EXT)
            raise
        except Exception:
            status("needs_attention", error=traceback.format_exc())
            notify_progress(EXT)
            raise

