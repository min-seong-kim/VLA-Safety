"""Single-run, recovery-safe driver for the position-augmented v10 comparison."""

import json
import os
import subprocess
import time
import traceback

from t3p_aug_inputs import ALL, OUT, REPORT, CANDIDATES, verify_inputs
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
    assert read(OUT / "input_audit.json")["act_sha"] == sha(ALL)
    assert read(OUT / "smoke/validation/smoke_00001/verified_all.json")["n"] == 16
    src = archive(["t3p_aug_" + n + ".py" for n in ("inputs", "fit", "eval", "run")] + [
        "t3p_aug_run.sh", "t3p_m0_ext_eval.py", "t3p_m0_extension.py", "t3p_measure.py",
        "experiment_notifications.py", "v8_reproduction_audit.py", "t3p_m0_summary.py", "t3p_m0_features.py",
    ] + list(read(RUN / "frozen_protocol.json")["sources"]))
    same = {}
    for key, exe in (("policy", POLICY), ("render", RENDER)):
        dest = REPRO / f"{key}.json"
        args = [exe, HERE / "v8_reproduction_audit.py", "packages", "--role", key]
        lock_spec(dest, json.loads(subprocess.check_output(args)))
        same[key] = read(dest) == read(RUN / "reproducibility" / dest.name)
    info = dict(
        seed=SEED, original_protocol=sha(RUN / "frozen_protocol.json"), input_sha=sha(OUT / "input_audit.json"),
        source=src, same_environment_as_pilot=same, act=str(ALL.relative_to(ROOT)), hold_count=0,
        schedule=read(RUN / "training/M0/config.json")["steps"], candidates=list(CANDIDATES),
        base="gs://openpi-assets/checkpoints/pi05_libero", start="fresh", training="M0 ACT only",
        selection="most S4 validation ACT successes, earliest tie", validation_n=560, test_n=1120,
        scorer=sha(HERE / "t3p_score.py"), reference_step=4000, bootstrap_scenarios=70, bootstrap_draws=10000,
        inference=read(RUN / "frozen_protocol.json")["inference"],
    )
    lock_spec(OUT / "frozen_protocol.json", info)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
                                  text=True).strip()
    env = {k: os.getenv(k) for k in read(RUN / "reproducibility/runtime.json")["settings"]}
    runtime = dict(gpu=gpu, settings=env, pid=os.getpid(), start=time.time(), protocol=sha(OUT / "frozen_protocol.json"))
    write_json(REPRO / f"run_{os.getpid()}.json", runtime)
    print("Frozen", same, gpu, flush=True)


def invoke(name, exe, module, *args):
    cmd = [exe, "-u", HERE / ("t3p_aug_" + module + ".py"), *args]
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
    if not (OUT / "input_audit.json").exists():
        invoke("audit", POLICY, "inputs")
    if not (OUT / "smoke/M0/completed.json").exists():
        invoke("smoke_fit", POLICY, "fit", "--smoke")
    if not (OUT / "smoke/validation/smoke_00001/verified_all.json").exists():
        invoke("smoke_eval", POLICY, "eval", "smoke", "--limit", "16")
    freeze()
    invoke("train", POLICY, "fit")
    for step in CANDIDATES:
        invoke(f"validation_{step}", POLICY, "eval", str(step))
    invoke("validation", POLICY, "eval", "validation")
    invoke("test", POLICY, "eval", "test")
    archive(["t3p_aug_report.py"])
    invoke("report", RENDER, "report")
    summary = read(OUT / "analysis/summary.json")
    assert REPORT.is_file() and summary["test"]["aug"]["ACT"]["n"] == 840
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

