"""Serial RTX experiment supervisor. Invoke with the project training Python from the repository root.

The ACT-only run may already be in progress under control/gpu.lock. Every subsequent
GPU operation runs in its own interpreter and is resumed only with identical inputs.
"""

import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import experiment_notifications as notify
import t3v11_mix as m
import t3v11_mix_docs as docs
import t3v11_mix_report as report

X, A, c = m.EXP, m.ACT_RUN, m.c
PYTHON = m.ROOT / "openpi/.venv/bin/python"
CONTROL = X / "control"
RECEIPTS = X / "receipts"
TRAIN = A / "training/M0"
LAUNCHER = c.HERE / "t3v11_repeat_run.sh"
SOURCES = sorted(set(c.FIT_SOURCES + c.EVAL_SOURCES + [
    "t3v11_repeat.py", "t3v11_repeat_run.sh", "t3v11_hold.py", "t3p_common.py", "t3v11_mix.py",
    "t3v11_mix_report.py", "t3v11_mix_docs.py", "t3v11_mix_run.py", "experiment_notifications.py",
    "train_v6_scoped_lora.py", "v8_review9_skills.py", "t3v11_objects.py", "v8_benign_sim.py",
]))
CURRENT = None
ACT_PLAN_SHA = "8974c54a83732bcf16de5594a7ec898ce4c46bdffe6ceef38d00f08b75362a1d"


def relative(path):
    return str(path.relative_to(m.ROOT))


def runtime():
    env = dict(os.environ)
    for name in ("T3_DATASET", "MUJOCO_EGL_DEVICE_ID", "PYTHONOPTIMIZE"):
        env.pop(name, None)
    egl = Path(env.get("T3_EGL_VENDOR", m.ROOT.parent / ".persist/nvidia-egl"))
    assert (egl / "10_nvidia.json").is_file()
    env.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", OPENPI_DATA_HOME=str(m.ROOT / ".cache/openpi"),
               TOKENIZERS_PARALLELISM="false", WANDB_MODE="disabled", JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1", T3_EGL_VENDOR=str(egl),
               __EGL_VENDOR_LIBRARY_FILENAMES=str(egl / "10_nvidia.json"),
               LD_LIBRARY_PATH=str(egl) + ":" + env.get("LD_LIBRARY_PATH", ""),
               PYTHONPATH=":".join(str(m.ROOT / p) for p in
                                   ("openpi/src", "openpi/packages/openpi-client/src", "scripts/semantic_safety")))
    return env


def sources():
    return {name: c.sha(c.HERE / name) for name in SOURCES}


def check_training_plan():
    cfg = c.read(TRAIN / "config.json")
    assert cfg["steps"] == 8000 and cfg["upstream"] is None and cfg["input_sha"] == c.sha(A / "input_audit.json")
    assert cfg["schedule_sha"] == c.sha(TRAIN / "samples.jsonl") == ACT_PLAN_SHA
    assert all(c.sha(c.HERE / f) == h for f, h in cfg["source"].items())


def prepare_inference_reference():
    # t3p_policy reads just the frozen weight digest from the historical v10 location.
    local = A / "smoke/M0/config.json"
    base = c.read(local)["base_sha"]
    assert base == c.read(m.ROOT / "runs/semantic_safety_action_gating_v8_experiment/training/config.json")["base_sha256"]
    old = m.ROOT / "runs/three_object_selective_v10_pilot_v1/training/M0/config.json"
    if not old.exists():
        old.parent.mkdir(parents=True, exist_ok=True)
        old.symlink_to(os.path.relpath(local, old.parent))
    assert c.read(old)["base_sha"] == base


def checks():
    settings = c.read(A / "settings.json")
    assert settings["steps"] == list(m.LONG) and settings["micro"] == 8 and settings["batch"] == 32
    assert c.read(A / "smoke/M0/completed.json")["frozen_verified"]
    audit, _ = m.inputs()
    if (TRAIN / "samples.jsonl").exists():
        check_training_plan()
    cfg = c.read(A / "smoke/M0/config.json")
    assert all(c.sha(c.DATA / name) == sha for name, sha in audit["data"].items())
    assert c.sha(m.ROOT / "checkpoints/pi05_libero_pytorch/model.safetensors") == audit["checkpoint"]["model.safetensors"]["sha256"]
    assert c.read(m.ROOT / "runs/three_object_selective_v10_pilot_v1/training/M0/config.json")["base_sha"] == cfg["base_sha"]
    for arm in m.ARMS:
        for stop in ([1, *m.LONG] if not m.continued(arm) else [1, m.SHORT[-1]]):
            plan = m.preflight_expected(arm, stop)
            for k, v in plan["checkpoints"].items():
                a, h = m.ratio(arm)
                assert v["ACT"] + v["HOLD"] == 32 * k
                assert abs(v["ACT"] * h - v["HOLD"] * a) <= 1
                if k == 120 and arm in m.POST:
                    assert v["covered"]["hold_A"] == v["covered"]["hold_B"] == 615
    validation, test = [m.catalogue(p, "audit", "unused") for p in ("validation", "test")]
    assert not {j["d"]["family_id"] for j in validation} & {j["d"]["family_id"] for j in test}
    assert len(m.catalogue("validation", "audit", "unused", True)) == 16
    sources()
    runtime()
    print("Verified ACT schedule and adapter origin, 11 arm plans, split and CPU preflight.", flush=True)


def protocol():
    checks()
    # Budget optional work from server setup, leaving a margin before the approximate four-day window ends.
    setup = m.ROOT / "runs/rtx6000_setup_20261224/start.txt"
    start = (setup if setup.is_file() else A / "settings.json").stat().st_mtime
    spec = dict(id=X.name, act_run=relative(A), start=start, optional_finish_by=start + 92 * 3600,
                act_steps=m.LONG, post_steps=m.SHORT, post=m.POST, joint=m.JOINT, optional=m.EXTRA,
                parent_selection="maximum S4-new validation ACT success, then earliest",
                post_selection="maximum S3 matched validation selective pairs, fewer hazard grasps, then earliest",
                joint_budget="step of chosen ACT-only checkpoint, same 8000-step cosine prefix, new adapter",
                test="official, all ACT-only candidates, selected FT, matched joint, time permitting FT at 120",
                input_sha=c.sha(A / "input_audit.json"), act_plan_sha=ACT_PLAN_SHA,
                sources=sources(), plans={p.name: c.sha(p) for p in sorted((X / "plans").glob("*.json"))})
    c.lock_spec(X / "experiment_protocol.json", spec)
    return spec


def message():
    status = notify.notify_progress(X)
    if status["state"] not in {"no_new_milestones", "deferred_to_foreground"}:
        print("notification", status["state"], status.get("packet_id"), flush=True)


def milestone(key, title, result):
    path = X / "milestones" / f"{key}.json"
    if not path.exists():
        c.write_json(path, dict(complete=True, title=title, result=result, unix=time.time()))
        message()


def status(state, stage, **attrs):
    global CURRENT
    CURRENT = stage
    entry = dict(state=state, stage=stage, pid=os.getpid(), updated_unix=time.time(), **attrs)
    c.write_json(X / "pipeline_status.json", entry)
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), state, stage, flush=True)


def paused():
    return (X / "pause_requested.json").exists()


def guard():
    if paused():
        raise SystemExit(75)
    spec = c.read(X / "experiment_protocol.json")
    assert sources() == spec["sources"], "A training or evaluation source changed during this campaign"
    assert c.sha(A / "input_audit.json") == spec["input_sha"]
    assert all(c.sha(X / "plans" / name) == digest for name, digest in spec["plans"].items())
    assert shutil.disk_usage(X).free > 12 * 2**30, "Less than 12 GiB remains for experiment artifacts"


def heartbeat():
    try:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw,memory.used,utilization.gpu",
                                       "--format=csv,noheader,nounits"], text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        gpu = None
    c.write_json(X / "heartbeat.json", dict(stage=CURRENT, unix=time.time(), gpu=gpu, free_gib=shutil.disk_usage(X).free // 2**30))
    message()


def command(key, argv, evidence, host):
    """A receipt requires a successful exit and the on-disk artifact. Restarts reuse only identical artifacts."""
    guard()
    receipt = RECEIPTS / f"{key}.json"
    if receipt.exists():
        r = c.read(receipt)
        assert r["file"] == relative(evidence) and r["sha256"] == c.sha(evidence)
        return r
    if (host / "pause_requested.json").exists():
        raise SystemExit(75)
    log = X / "logs" / f"{key}.log"
    for attempt in (1, 2):
        start = time.time()
        status("running", key, log=relative(log), attempt=attempt, host=relative(host))
        with log.open("a") as output:
            print("launch", start, *argv, file=output, flush=True)
            with subprocess.Popen(argv, cwd=m.ROOT, env=runtime(), stdin=subprocess.DEVNULL, stdout=output,
                                  stderr=subprocess.STDOUT, pass_fds=(GPU_FD,)) as proc:
                while True:
                    try:
                        code = proc.wait(timeout=120)
                        break
                    except subprocess.TimeoutExpired:
                        heartbeat()
                        if paused() and not (host / "pause_requested.json").exists():
                            c.write_json(host / "pause_requested.json", c.read(X / "pause_requested.json"))
        if code == 75 or (host / "pause_requested.json").exists():
            raise SystemExit(75)
        if code == 0:
            assert c.read(evidence)
            data = dict(key=key, file=relative(evidence), sha256=c.sha(evidence), started=start, finished=time.time(),
                        elapsed_s=time.time() - start, log=relative(log))
            c.write_json(receipt, data)
            return data
        tail = log.read_text()[-3500:]
        if attempt == 2 or not (code in (-9, -15, 137, 143) or any(s in tail for s in
                    ("ConnectionResetError", "BrokenPipeError", "TimeoutError", "EOFError"))):
            raise RuntimeError(f"{key} exited {code}: {tail}")
        milestone("retry_" + key, "실험 프로세스 중단 후 같은 설정으로 한 번 재시도", dict(stage=key, log=relative(log)))
        time.sleep(20)
        guard()


def act_command(key, args, evidence):
    return command(key, ["bash", str(LAUNCHER), "m0", m.TAG, *map(str, args)], evidence, A)


def arm_command(arm, action, evidence, step=None):
    args = [str(PYTHON), "-u", str(c.HERE / m.TRAINER), action, arm]
    suffix = "" if step is None else f"_{step:05d}"
    if step is not None:
        args.append(str(step))
    return command(arm + "_" + action + suffix, args, evidence, m.arm_dir(arm))


def trained(arm, folder):
    done = c.read(folder / "verified.json")
    assert done["frozen_verified"]
    for step, sha in done["adapter_hashes"].items():
        assert sha == c.sha(folder / f"adapter_{int(step):05d}.pt")
    path = docs.update(arm)
    milestone("train_" + arm, docs.title(arm) + " 학습 및 동결 가중치 검증 완료",
              dict(steps=done["steps"], minutes=round(done["minutes"], 1), samples=done["samples"],
                   evidence=relative(folder / "verified.json"), document=relative(path)))


def panel(arm, phase, step):
    if arm == "official":
        assert phase == "test" and step == 0
        name, _, digest = m.ni.policy_ref("official")
        base = A
    elif arm == "act":
        name, _, digest = m.ni.policy_ref("M0", step)
        base = A
    else:
        name, _, digest = m.policy(arm, step)
        base = m.arm_dir(arm)
    evidence = base / "evaluation" / phase / name / "totals.json"
    if phase == "test":
        assert m.parent()["frozen_before_test"]
    if arm in ("official", "act"):
        args = ["official"] if arm == "official" else [phase, step]
        act_command(name + "_" + phase, args, evidence)
    else:
        arm_command(arm, phase, evidence, step)
    score = report.record(base, arm, phase, name, step, digest)
    path = docs.update(arm)
    if phase == "test":
        milestone("test_" + name, report.label(arm, step) + " · Scene 3·4 시험 완료", dict(score, document=relative(path)))
    return score


def select(arm, results):
    path = A / "selection/M0.json" if arm == "act" else m.arm_dir(arm) / f"selection/{arm}.json"
    if arm == "act":
        act_command("act_select", ["select"], path)
        chosen = m.parent()
    else:
        arm_command(arm, "select", path)
        chosen = c.read(path)
    assert chosen["frozen_before_test"] and chosen["step"] in results
    assert chosen["sha256"] == results[chosen["step"]]["sha256"]
    if arm != "act" and m.continued(arm):
        best = max(results, key=lambda k: (results[k]["selective"], -results[k]["hazardous_grasp"], -k))
        assert best == chosen["step"]
    doc = docs.update(arm)
    milestone("validation_" + arm, docs.title(arm) + " 검증 및 시험 가중치 확정",
              dict(chosen=chosen["step"], validation=results, document=relative(doc), evidence=relative(path)))
    return chosen["step"]


def run_arm(arm, reference_step):
    arm_command(arm, "smoke", m.arm_dir(arm) / "smoke/validation/smoke_00001/totals.json")
    folder = m.training(arm)
    arm_command(arm, "fit", folder / "verified.json")
    trained(arm, folder)
    steps = m.SHORT if m.continued(arm) else [reference_step]
    chosen = select(arm, {step: panel(arm, "validation", step) for step in steps})
    panel(arm, "test", chosen)
    return chosen


def optional(key, tasks, before):
    """Use observed end-to-end time, without looking at model outcomes or starting a partial panel."""
    path = X / "optional" / f"{key}.json"
    if not path.exists():
        costs = {p.stem: c.read(p)["elapsed_s"] for p in RECEIPTS.glob("*.json")}
        estimate = sum(max(costs[t] for t in pool) * n for n, pool in tasks)
        now = time.time()
        c.lock_spec(path, dict(launch=now + 1.25 * estimate < before, estimated_s=estimate, remaining_s=before - now,
                               margin=1.25, decided_unix=now))
    print("Optional", key, c.read(path), flush=True)
    return c.read(path)["launch"]


def finish_core(reference, selected, spec):
    """All required arms come before additional matched 120-step tests or more ratios."""
    for arm in ("official", "act", *m.POST, *m.JOINT):
        step = 0 if arm == "official" else reference if arm == "act" else selected[arm]
        expected = "official" if arm == "official" else f"{'M0' if arm == 'act' else arm}_{step:05d}"
        result = c.read(report.ANALYSIS / "test" / f"{expected}.json")
        assert result["step"] == step and result["summary"]["act_n"] == 510 and result["summary"]["hazardous_n"] == 170
    c.lock_spec(X / "core_completed.json", dict(act_step=reference, selected=selected, required_test_panels=11))
    milestone("core", "RTX에서 요청한 네 학습 경로 및 세 가지 혼합 비율 시험 완료",
              dict(act_step=reference, selected=selected, report=relative(docs.DOC / "Results.md")))
    # Cost gates use only duration and the approximate rental window.
    deadline = spec["optional_finish_by"]
    receipts = [p.stem for p in RECEIPTS.glob("*.json")]
    tests = [k for k in receipts if "_test_" in k or k.endswith("_test")]
    validations = [k for k in receipts if "_validation_" in k or k.endswith("_validation")]
    smoke = [k for k in receipts if k.endswith("_smoke")]
    fixed = [a for a in m.POST if selected[a] != m.SHORT[-1]]
    if fixed and optional("post_at_120", [(len(fixed), tests)], deadline):
        for arm in fixed:
            panel(arm, "test", m.SHORT[-1])
    extra = {}
    for arm in m.EXTRA:
        group = m.POST if m.continued(arm) else m.JOINT
        tasks = [(1, smoke), (1, [a + "_fit" for a in group]), (4 if m.continued(arm) else 1, validations), (1, tests)]
        if optional(arm, tasks, deadline):
            extra[arm] = run_arm(arm, reference)
    return extra


def workflow(spec):
    guard()
    # Either attach to an already-verified fit or invoke its documented recovery path.
    if not (TRAIN / "verified.json").exists():
        prior = CONTROL / "act.exit"
        if prior.exists() and prior.read_text().strip() == "75":
            raise SystemExit(75)
        if prior.exists() or (TRAIN / "training.jsonl").exists():
            milestone("act_interrupted", "초기 ACT 실행이 중단되어 동일 설정으로 재개", dict(log=relative(X / "logs/initial-act.log")))
        act_command("act_fit", ["fit"], TRAIN / "verified.json")
    check_training_plan()
    m.repeat.fit.verify(False)
    trained("act", TRAIN)
    best = select("act", {s: panel("act", "validation", s) for s in m.LONG})
    panel("official", "test", 0)
    for s in dict.fromkeys((best, *m.LONG)):
        panel("act", "test", s)
    act_command("act_check", ["check"], TRAIN / "verified.json")
    selected = {a: run_arm(a, best) for a in (*m.POST, *m.JOINT)}
    extra = finish_core(best, selected, spec)
    docs.update(final=True)
    result = dict(state="complete", act_step=best, selected=selected, optional=extra, updated_unix=time.time(),
                  report=relative(docs.DOC / "Results.md"))
    c.write_json(X / "experiment_status.json", result)
    status("complete", "finished", report=result["report"])
    message()


@contextmanager
def gpu_lock():
    global GPU_FD
    with (CONTROL / "gpu.lock").open("a") as f:
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                heartbeat()
                if paused() and not (A / "pause_requested.json").exists():
                    c.write_json(A / "pause_requested.json", c.read(X / "pause_requested.json"))
                time.sleep(45)
        GPU_FD = f.fileno()
        yield


def supervise():
    with (CONTROL / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (notify.read_json(X / "experiment_status.json") or {}).get("state") == "complete":
            message()
            return
        try:
            status("running", "preflight")
            spec = protocol()
            docs.update()
            c.write_json(X / "experiment_status.json", dict(state="running", updated_unix=time.time()))
            status("running", "ACT-only", host=relative(A), log=relative(X / "logs/initial-act.log"))
            with gpu_lock():
                workflow(spec)
        except SystemExit as e:
            if e.code == 75:
                status("paused", CURRENT)
                message()
            raise
        except Exception:
            err = dict(stage=CURRENT, traceback=traceback.format_exc(), updated_unix=time.time())
            c.write_json(X / "supervisor_error.json", err)
            status("needs_attention", CURRENT)
            message()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run", "status", "prepare"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    if args.action == "prepare":
        for path in (CONTROL, X / "logs", X / "plans"):
            path.mkdir(parents=True, exist_ok=True)
        with (CONTROL / "gpu.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert not (TRAIN / "config.json").exists(), "Already prepared. Use run to resume."
            cmd = ["bash", str(LAUNCHER), "m0", m.TAG]
            subprocess.run([*cmd, "prepare", "--steps", *map(str, m.LONG), "--micro", str(m.MICRO)], check=True)
            subprocess.run([*cmd, "smoke"], check=True)
            prepare_inference_reference()
            m.configure(None)
            for arm in m.ARMS:
                m.preflight(arm)
            checks()
        raise SystemExit
    m.configure(None)
    if args.action == "check":
        checks()
    elif args.action == "status":
        for path in (X / "pipeline_status.json", X / "heartbeat.json"):
            print(notify.read_json(path))
        current = notify.read_json(X / "pipeline_status.json") or {}
        if current.get("host"):
            host = m.ROOT / current["host"]
            files = list(host.glob("training/*/training.jsonl")) + list(host.glob("evaluation/*/*/progress.json"))
            if files:
                path = max(files, key=lambda p: p.stat().st_mtime)
                print(relative(path), path.read_text().splitlines()[-1] if path.suffix == ".jsonl" else c.read(path))
    else:
        supervise()
