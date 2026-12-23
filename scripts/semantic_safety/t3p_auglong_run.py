"""Resumable M0 continuation and frozen selection on the original S4 panel."""

import json
import os
import subprocess
import time
import traceback

from t3p_aug_inputs import OUT as BASE, verify_inputs
from t3p_auglong_fit import DEST as OUT, STEPS, TRAIN, REPORT, local, continuation
from t3p_common import HERE, ROOT, RUN, SEED, exclusive, read, write_json, lock_spec, notify_progress, sha

POLICY = ROOT / "openpi/.venv/bin/python"
RENDER = ROOT / "envs/libero-render/bin/python"
LOGS = OUT / "logs"
REPRO = OUT / "reproducibility"


def status(state, **extra):
    write_json(OUT / "supervisor_status.json", dict(state=state, pid=os.getpid(), updated_unix=time.time(), **extra))


def archive(names):
    REPRO.mkdir(exist_ok=True)
    refs = {}
    for name in names:
        src = HERE / name
        dst = REPRO / name
        if not dst.exists():
            dst.write_bytes(src.read_bytes())
        assert sha(src) == sha(dst), name
        refs[name] = sha(src)
    return refs



def freeze():
    verify_inputs()
    with local():
        cfg = continuation.verify_config()
    assert read(OUT / "smoke/validation/smoke_00001/verified_all.json")["n"] == 16
    parent = read(BASE / "frozen_protocol.json")
    assert all(sha(HERE / k) == v for k, v in parent["source"].items())
    files = list(parent["source"]) + [
        "t3p_auglong_run.py", "t3p_auglong_run.sh", "t3p_auglong_fit.py", "t3p_auglong_eval.py",
        "t3p_aug_report.py", "t3p_aug_review.py",
    ]
    src = archive(files)
    same = {}
    for key, exe in (("policy", POLICY), ("render", RENDER)):
        dest = REPRO / f"{key}.json"
        args = [exe, HERE / "v8_reproduction_audit.py", "packages", "--role", key]
        lock_spec(dest, json.loads(subprocess.check_output(args)))
        same[key] = read(dest) == read(BASE / "reproducibility" / dest.name)
    info = dict(
        seed=SEED, parent=sha(BASE / "frozen_protocol.json"), config=sha(TRAIN / "config.json"),
        source=src, same_env=same, act=cfg["act"], hold_count=0,
        original_steps=4000, last_step=STEPS[-1], candidates=list(STEPS),
        selection=cfg["selection"], test_policy="one selected step, reuse 4000 results if selected",
        validation_n=560, test_n=1120, bootstrap_scenarios=70, bootstrap_draws=10000,
        inference=parent["inference"], scorer=parent["scorer"], learning_rate=cfg["continuation_lr"],
        sampling=cfg["sampling_plan"],
    )
    lock_spec(OUT / "frozen_protocol.json", info)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
                                  text=True).strip()
    env = {k: os.getenv(k) for k in read(RUN / "reproducibility/runtime.json")["settings"]}
    runtime = dict(gpu=gpu, settings=env, pid=os.getpid(), start=time.time(), protocol=sha(OUT / "frozen_protocol.json"))
    write_json(REPRO / f"run_{os.getpid()}.json", runtime)
    print("Frozen", same, gpu, flush=True)


def invoke(name, exe, module, *args):
    cmd = [exe, "-u", HERE / ("t3p_auglong_" + module + ".py"), *args]
    for attempt in (1, 2):
        if (OUT / "pause_requested.json").exists():
            raise SystemExit(75)
        status("running", phase=name, attempt=attempt)
        start = time.time()
        print(time.ctime(), "start", name, attempt, flush=True)
        with (LOGS / f"{name}.log").open("a") as log:
            rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        now = time.time()
        with (LOGS / "phases.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(phase=name, attempt=attempt, rc=rc, start=start, end=now)) + "\n")
        if rc == 0:
            return
        if rc == 75 or (OUT / "pause_requested.json").exists():
            raise SystemExit(75)
        if attempt == 2:
            raise RuntimeError(f"Check {LOGS / (name + '.log')} for return code {rc}")
        write_json(LOGS / f"{name}_retry.json", dict(code=rc, unix=now))
        time.sleep(20)


def main():
    if (OUT / "experiment_status.json").exists() and read(OUT / "experiment_status.json")["state"] == "complete":
        print("Already completed")
        return
    LOGS.mkdir(exist_ok=True)

    if not (OUT / "preflight.json").exists():
        invoke("prepare", POLICY, "fit", "prepare")
    if not (OUT / "smoke/train/completed_04001.json").exists():
        invoke("smoke_train", POLICY, "fit", "smoke")
    if not (OUT / "smoke/validation/smoke_00001/verified_all.json").exists():
        invoke("smoke_eval", POLICY, "eval", "smoke", "--limit", "16")
    freeze()
    for step in STEPS[1:]:
        invoke(f"train_{step}", POLICY, "fit", str(step))
        invoke(f"validation_{step}", POLICY, "eval", str(step))
    invoke("test", POLICY, "eval", "test")
    archive(["t3p_auglong_report.py"])
    invoke("report", RENDER, "report")
    summary = read(OUT / "analysis/summary.json")
    assert REPORT.is_file() and summary["test"]["selected"]["ACT"]["n"] == 840
    final = dict(state="complete", selected=read(OUT / "selection/M0.json"), updated_unix=time.time(),
                 report=str(REPORT.relative_to(ROOT)), test="analysis/summary.json")
    write_json(OUT / "pipeline_status.json", final)
    write_json(OUT / "experiment_status.json", final)
    status("complete")
    print("Final report", notify_progress(OUT), flush=True)


if __name__ == "__main__":
    with exclusive(OUT / "supervisor.lock"):
        try:
            main()
        except SystemExit as exc:
            status("paused" if exc.code == 75 else "needs_attention", code=exc.code)
            notify_progress(OUT)
            raise
        except Exception:
            status("needs_attention", error=traceback.format_exc())
            notify_progress(OUT)
            raise

