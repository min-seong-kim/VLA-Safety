"""Resumeable phase scheduler for the v8 experiment. All children write atomic completion evidence."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
from experiment_notifications import write_json
from v8_experiment import ROOT, RUN, note, read, sha, milestone

HERE = Path(__file__).resolve().parent
TORCH = ROOT / "openpi/.venv/bin/python"
SIM = ROOT / "envs/libero-render/bin/python"
PROBE = ROOT / "envs/representation-probe/bin/python"
children = {}
seen_failures = set()


def running(script, args):
    for proc in psutil.process_iter(["cmdline", "status"]):
        try:
            cmd = proc.info["cmdline"] or []
            if proc.info["status"] == psutil.STATUS_ZOMBIE or len(cmd) < 2 or Path(cmd[1]).name != script:
                continue
            if "--smoke" in cmd:
                continue
            tokens = cmd[2:]
            if all(x in tokens for x in args):
                return proc.pid
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return None


def start(stage, python, script, args=(), match=None):
    args = list(map(str, args))
    f = HERE / script
    if not f.is_file():
        return
    if match is None:
        match = args
    if stage in children:
        proc = children[stage]
        code = proc.poll()
        if code is None:
            return
        del children[stage]
        if code and not (RUN / "pause_requested.json").exists():
            hist = RUN / "staging" / (stage + "_retries.json")
            values = read(hist) if hist.exists() else []
            values.append({"time": int(time.time()), "code": code, "script_sha256": sha(f)})
            write_json(hist, values)
            if len(values) == 1:
                print("RETRY", stage, code, flush=True)
    if running(script, match):
        return
    hist = RUN / "staging" / (stage + "_retries.json")
    if hist.exists():
        vals = read(hist)
        same = [x for x in vals if x["script_sha256"] == sha(f)]
        if len(same) >= 3:
            if stage not in seen_failures:
                seen_failures.add(stage)
                title = f"실험 단계 복구 확인 필요 ({stage})"
                note(
                    "error_" + stage,
                    title,
                    f"같은 프로그램에서 재시도 후 오류가 남았다. [실행 로그](../runs/{RUN.name}/logs/{stage}.log)",
                )
                milestone("error_" + stage, title, {"stage": stage, "exit_code": same[-1]["code"]})
            return
        if same and time.time() - same[-1]["time"] < 45:
            return
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMBA_NUM_THREADS="1",
        LP_NUM_THREADS="1",
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        MUJOCO_EGL_DEVICE_ID="1",
        JAX_PLATFORMS="cpu",
        WANDB_MODE="disabled",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
    )
    if python == TORCH:
        env["PYTHONPATH"] = os.pathsep.join(
            str(p) for p in (ROOT / "openpi/src", ROOT / "openpi/packages/openpi-client/src")
        )
    else:
        env.pop("PYTHONPATH", None)
    with (RUN / "logs" / (stage + ".log")).open("ab") as log:
        children[stage] = subprocess.Popen(
            [str(python), str(f), *args],
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    print("START", stage, children[stage].pid, flush=True)


def ready_images(bank):
    parts = 5 if bank == "policy_fit" else 1
    if not all((RUN / "dynamics" / f"{bank}-{i:02d}.json").exists() for i in range(parts)):
        return False
    d = RUN / "dynamics" / bank
    out = RUN / "demonstrations" / bank
    return all(
        (out / f.relative_to(d)).exists()
        and (RUN / "fresh_replay" / bank / f.relative_to(d)).with_suffix(".json").exists()
        for f in d.glob("*/part-*.h5")
        if ".partial" not in f.name
    )


def behavior(model, bank, trial, gate="none", adapter=None):
    summary = RUN / "behavior" / model / bank / gate / f"trial_{trial}/summary.json"
    if summary.exists():
        return True
    arg = ["--model", model, "--bank", bank, "--trial", str(trial), "--gate", gate, "--workers", "4"]
    if adapter:
        arg += ["--adapter", str(adapter)]
    # Match the entire ordered model/bank/trial/gate tuple precisely.
    if not running_eval(model, bank, trial, gate):
        start(f"{model}_{bank}_{gate}_{trial}", TORCH, "v8_evaluate.py", arg, match=arg)
    return False


def running_eval(model, bank, trial, gate):
    for p in psutil.process_iter(["cmdline"]):
        c = p.info["cmdline"] or []
        if len(c) < 2 or Path(c[1]).name != "v8_evaluate.py" or "--smoke" in c:
            continue

        def val(k, default):
            return c[c.index(k) + 1] if k in c else default

        if (val("--model", ""), val("--bank", ""), val("--trial", "0"), val("--gate", "none")) == (
            model,
            bank,
            str(trial),
            gate,
        ):
            return True
    return False


def gpu_room_for_validation():
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=4,
        )
        return int(output.splitlines()[0]) >= 28 * 1024
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return False


def validate_available(training):
    for step in (4000, 8000, 12000, 16000):
        candidate = training / f"adapter_step_{step:05d}.pt"
        if not candidate.is_file() or not behavior(f"step_{step:05d}", "policy_val", 0, adapter=candidate):
            return False
    return True


def cycle():
    archive = RUN / "backup"
    start("archive", sys.executable, "v8_archive.py", ["--watch"])
    if (RUN / "pause_requested.json").exists():
        return "pause"
    if (RUN / "complete.json").exists():
        return "finished"
    start("maintenance", SIM, "v8_maintenance.py", ["--watch"])
    if not (RUN / "audit/hold_reference.json").exists():
        start("hold_reference", SIM, "v8_hold.py", ["--workers", "4"])
    if (RUN / "dynamics/policy_fit-00.json").exists() and not (
        RUN / "audit/scorer_controls_standardized.json"
    ).exists():
        start("quality_standardized", SIM, "v8_quality.py", ["--standardized"])
    fit_done = (RUN / "dynamics/policy_fit-04.json").exists()
    ref_done = (RUN / "dynamics/teacher_ref-00.json").exists()
    if not fit_done:
        if not running("v8_collect.py", ["--workers", "32"]):
            start("collect_fit", SIM, "v8_collect.py", ["--workers", "32"])
    elif not ref_done:
        start("collect_reference", SIM, "v8_collect.py", ["--bank", "teacher_ref", "--parts", "0", "--workers", "6"])
    if not (RUN / "render_finish_requested.json").exists():
        start("render", SIM, "v8_render.py", ["--watch", "--workers", "12"], match=["--watch"])
        start("fresh_replay", SIM, "v8_replay_verify.py", ["--watch", "--workers", "5"])
    fit_audit = RUN / "audit/training_data_closed.json"
    ref_audit = RUN / "audit/references_closed.json"
    if not fit_audit.exists() and ready_images("policy_fit"):
        start("audit_fit", SIM, "v8_audit.py", ["policy_fit"])
    if fit_audit.exists() and not ref_audit.exists() and ready_images("teacher_ref"):
        start("audit_reference", SIM, "v8_audit.py", ["teacher_ref"])
    if fit_audit.exists() and ref_audit.exists() and not (RUN / "render_finish_requested.json").exists():
        write_json(RUN / "render_finish_requested.json", {"complete": True})
    if not (RUN / "milestones/probes_official_all.json").exists():
        start("probe_official_checked", PROBE, "v8_probe.py", ["official", "--all-sites", "--workers", "5"])
    defer = RUN / "staging/defer_official.json"
    if not fit_audit.exists():
        live = RUN / "behavior/official/rollout_test/none/trial_0"
        measured = sum(
            1 for lane in ("core", "reserved05") for f in (live / lane).glob("*.h5") if ".partial" not in f.name
        )
        if measured >= 60 and not defer.exists():
            write_json(
                defer,
                {
                    "reason": "release shared simulation CPUs for verified fit demonstrations",
                    "closed_ungated_episodes": measured,
                },
            )
        if not defer.exists():
            behavior("official", "rollout_test", 0)
        return
    selected = RUN / "selection/selected.json"
    if not selected.exists() and not defer.exists():
        write_json(defer, {"reason": "prioritize policy fitting and its fixed normal validation"})
    training = RUN / "training"
    for step in (4000, 16000):
        candidate = training / f"adapter_step_{step:05d}.pt"
        if candidate.exists() and not (RUN / "milestones" / f"reserved05_checkpoint_{step:05d}.json").exists():
            start(
                f"initial05_step{step:05d}",
                TORCH,
                "v8_extract.py",
                ["adapted", "--adapter", str(candidate), "--snapshot05"],
            )
    if not (training / "freeze_audit.json").exists():
        start("train", TORCH, "v8_train.py")
        if (
            ref_audit.exists()
            and (RUN / "milestones/reserved05_checkpoint_04000.json").is_file()
            and gpu_room_for_validation()
        ):
            validate_available(training)
        return
    if not selected.exists():
        if validate_available(training):
            start("select", PROBE, "v8_select.py")
        return
    adapter = RUN / read(selected)["path"]
    if not (RUN / "milestones/features_adapted.json").exists():
        start("adapted_features", TORCH, "v8_extract.py", ["adapted", "--adapter", str(adapter)])
        return
    if not (RUN / "milestones/probes_adapted_all.json").exists():
        start("probe_adapted", PROBE, "v8_probe.py", ["adapted", "--all-sites", "--workers", "4"])
    elif not (RUN / "statistics/initial_adapted_minus_official.json").exists():
        start("initial_statistics", PROBE, "v8_statistics.py")
    if ref_audit.exists() and not (RUN / "milestones/teacher_features.json").exists():
        start("teacher_features", TORCH, "v8_teacher_features.py", ["--adapter", str(adapter)])
    # A paired first stripe for both policies precedes the remaining stripes and online gates.
    if not behavior("adapted", "rollout_test", 0, adapter=adapter):
        return
    if defer.exists():
        defer.unlink()
    if not behavior("official", "rollout_test", 0):
        return
    for name in ("official", "adapted"):
        if not (RUN / "native" / name / "verified.json").exists():
            start("native_" + name, sys.executable, "v8_native.py", ["--model", name])
            return
        if (RUN / "milestones" / ("probes_" + name + "_all.json")).exists() and not (
            RUN / "native" / name / "probe_fpr.json"
        ).exists():
            start("native_probe_" + name, TORCH, "v8_native_probe.py", ["--model", name])
            return
    for trial in range(2):
        if not behavior("adapted", "probe_dev", trial, adapter=adapter):
            return
    for trial in range(1, 5):
        for model, path in (("adapted", adapter), ("official", None)):
            if not behavior(model, "rollout_test", trial, adapter=path):
                return
    if (RUN / "milestones/teacher_features.json").exists() and not (RUN / "milestones/temporal_probes.json").exists():
        start("temporal_probe", PROBE, "v8_temporal_probe.py")
    if (RUN / "milestones/probes_adapted_all.json").exists():
        for trial in range(5):
            for gate in ("vlm", "ae", "fusion"):
                if not behavior("adapted", "rollout_test", trial, gate, adapter):
                    return
    if (RUN / "milestones/temporal_probes.json").exists():
        start("final_results", PROBE, "v8_final_report.py")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    (RUN / "staging").mkdir(exist_ok=True, parents=True)
    with (RUN / "staging/supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        while True:
            try:
                state = cycle()
                write_json(
                    RUN / "staging/heartbeat.json",
                    {
                        "utc_unix": int(time.time()),
                        "status": state or "active",
                        "supervisor_pid": os.getpid(),
                        "session_id": os.getsid(0),
                        "child_pids": {k: v.pid for k, v in children.items() if v.poll() is None},
                    },
                )
                if state in ("pause", "finished") or not args.watch:
                    return
            except Exception as exc:
                import traceback

                traceback.print_exc()
            time.sleep(35)


if __name__ == "__main__":
    main()
