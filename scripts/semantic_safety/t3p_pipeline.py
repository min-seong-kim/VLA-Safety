"""Sequential recovery-safe driver for the v10 pilot. One run, one selection per policy."""

import os, sys, subprocess, time, traceback, platform, json, zipfile, fcntl
from t3p_common import (
    RUN,
    ROOT,
    HERE,
    SEED,
    CANDIDATES,
    ACT,
    HOLD,
    DATA,
    read,
    lines,
    write_json,
    lock_spec,
    sha,
    milestone,
    exclusive,
    notify_progress,
)
from t3p_protocol import verify, check_sampling
from t3p_measure import STAGES, load, choose, totals, finalize_selection, test_rows, finish, detail

TORCH = ROOT / "openpi/.venv/bin/python"
SIM = ROOT / "envs/libero-render/bin/python"
STATUS = RUN / "supervisor_status.json"
LOGS = RUN / "logs"


def archive():
    d = RUN / "reproducibility"
    d.mkdir(exist_ok=True)
    for role, exe in (("policy", TORCH), ("render", SIM)):
        p = d / (role + ".json")
        if not p.exists():
            write_json(
                p,
                json.loads(
                    subprocess.check_output([exe, HERE / "v8_reproduction_audit.py", "packages", "--role", role])
                ),
            )

    def revision(folder):
        return subprocess.check_output(["git", "-C", folder, "rev-parse", "HEAD"], text=True).strip()

    if not (d / "runtime.json").exists():
        gpu = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], text=True
        ).strip()
        info = dict(
            seed=SEED,
            os=platform.platform(),
            git={k: revision(ROOT / k) for k in (".", "openpi", "third_party/libero")},
            gpu=gpu,
            protocol_sha256=sha(RUN / "frozen_protocol.json"),
            data_summary_sha256=sha(DATA / "summary.json"),
            settings={
                k: os.getenv(k)
                for k in [
                    "T3_DATASET",
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MUJOCO_GL",
                    "PYOPENGL_PLATFORM",
                    "__EGL_VENDOR_LIBRARY_FILENAMES",
                    "OPENPI_DATA_HOME",
                    "JAX_PLATFORMS",
                ]
            },
            sha256={
                p.name: sha(p)
                for p in [
                    ROOT / "environment.yml",
                    ROOT / "environment-render.yml",
                    d / "render.json",
                    d / "policy.json",
                ]
            },
        )
        write_json(d / "runtime.json", info)
    path = d / "source.zip"
    if not path.exists():
        files = [
            ROOT / "environment.yml",
            ROOT / "environment-render.yml",
            ACT,
            HOLD,
            DATA / "summary.json",
            RUN / "frozen_protocol.json",
            RUN / "input_audit.json",
        ]
        files += sorted(HERE.glob("*.py")) + [HERE / "t3p_run.sh", HERE / "t3p_reproduce.md"]
        files += sorted((ROOT / "openpi/src/openpi").rglob("*.py"))
        files += sorted((ROOT / "third_party/robosuite_vanilla").rglob("*.py"))
        with zipfile.ZipFile(path.with_suffix(".partial"), "w", zipfile.ZIP_DEFLATED) as z:
            for p in files:
                if p.is_file() and not p.is_symlink():
                    z.write(p, p.relative_to(ROOT))
        path.with_suffix(".partial").replace(path)
        write_json(d / "archive.json", {"sha256": sha(path)})


def state(stage, status="running", **kwargs):
    row = dict(state=status, stage=stage, pid=os.getpid(), updated_unix=time.time(), **kwargs)
    write_json(STATUS, row)
    print(json.dumps(row, ensure_ascii=False), flush=True)


def stop_if_paused():
    if (RUN / "pause_requested.json").exists():
        state("pause", "paused")
        notify_progress(RUN)
        raise SystemExit(75)


def wait_training_lock(stage):
    folder = RUN / "training" / stage
    if not folder.exists():
        return
    with (folder / "train.lock").open("a") as f:
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                time.sleep(30)


def preserve_partial_schedule(stage, step, which, split):
    """Validate a partial evaluation before the frozen worker re-emits its JSON schedule."""
    from t3p_evaluate import catalogue, policy_ref

    name, _, digest = policy_ref(stage, step)
    folder = RUN / "evaluation" / split / name
    path = folder / f"jobs_{which}.json"
    if not path.exists():
        return
    with exclusive(folder / "run.lock"):
        jobs = catalogue(split, which, name, digest)
        expected = [[j["id"], j["limit"], j["prompt"]] for j in jobs]
        # The original evaluator compared Python tuples with JSON arrays on resume.
        # Preserve the original manifest only after exact comparison as JSON arrays.
        if read(path) != dict(jobs=expected, model=name, sha256=digest, batch=16):
            raise ValueError(f"Partial evaluation schedule differs from the frozen inputs: {path}")
        path.rename(folder / f"partial_{which}_{time.time_ns()}.json")


def invoke(tag, command):
    log = LOGS / (tag + ".log")
    for attempt in range(3):
        stop_if_paused()
        if command[2] == HERE / "t3p_evaluate.py":
            preserve_partial_schedule(*command[3:])
        with log.open("a") as f:
            child = subprocess.Popen([str(z) for z in command], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
            state(tag, worker_pid=child.pid, attempt=attempt + 1)
            result = child.wait()
        stop_if_paused()
        if result == 0:
            return
        with (RUN / "retry_history.jsonl").open("a") as f:
            f.write(json.dumps(dict(stage=tag, code=result, log=str(log.relative_to(ROOT)), unix=time.time())) + "\n")
        if attempt < 2:
            time.sleep(20 * (attempt + 1))
    raise RuntimeError(f"{tag} failed, inspect {log}")


def train(stage):
    from t3p_report import update

    stop_if_paused()
    state("train_" + stage)
    folder = RUN / "training" / stage
    wait_training_lock(stage)
    if not (folder / "completed.json").exists():
        invoke(stage, [TORCH, "-u", HERE / "t3p_train.py", stage])
    complete = read(folder / "completed.json")
    hist = lines(folder / "training.jsonl")
    assert len(hist) == complete["steps"] == CANDIDATES[stage][-1]
    assert [x["step"] for x in hist] == list(range(1, len(hist) + 1))
    assert complete["frozen_verified"] and max(x["lr"] for x in hist) == 2.0e-4
    for k, h in complete["adapter_hashes"].items():
        assert sha(folder / f"adapter_{int(k):05d}.pt") == h
    lock_spec(RUN / "checks" / (stage + "_sampling.json"), check_sampling(stage))
    update()
    milestone("train_" + stage, stage + " 학습 및 동결 가중치 검사 완료", complete)


def evaluate(stage, step, which, split="validation"):
    from t3p_evaluate import policy_ref

    stop_if_paused()
    tag = f"{split}_{stage}_{step}_{which}"
    name = policy_ref(stage, step)[0]
    if not (RUN / "evaluation" / split / name / ("totals_" + which + ".json")).exists():
        invoke(tag, [TORCH, "-u", HERE / "t3p_evaluate.py", stage, step, which, split])
    return load(stage, step, which, split)


def validate(stage):
    from t3p_report import update

    if stage == "official":
        obj = {"step": 0}
    else:
        for step in CANDIDATES[stage]:
            evaluate(stage, step, "S4" if stage == "M0" else "S3")
        obj = choose(stage)
    rows = evaluate(stage, obj["step"], "all")
    values = totals(rows)
    lock_spec(RUN / "selection" / (stage + "_full.json"), values)
    update()
    milestone("validation_" + stage, stage + " 검증 완료", dict(selected_step=obj["step"], **values))


def main():
    from t3p_report import update, REPORT

    if (RUN / "experiment_status.json").exists() and read(RUN / "experiment_status.json").get("state") == "complete":
        return
    verify()
    archive()
    update()
    state("startup")
    train("M0")
    validate("official")
    validate("M0")
    for stage in ["M2", "M3"]:
        train(stage)
    for stage in ["M2", "M3"]:
        validate(stage)
        if (
            stage == "M2"
            and os.getenv("T3P_FIXED100") == "1"
            and not (RUN / "selection/frozen.json").exists()
            and not (RUN / "fixed100/protocol.json").exists()
        ):
            curve = read(RUN / "selection/M2_curve.json")
            if all(item["totals"]["joint"] == item["totals"]["groups"]["S3_hazard"]["commit"] == 0 for item in curve):
                invoke("fixed100_pretest", [SIM, "-u", HERE / "t3p_fixed100.py", "declare"])
    choices = finalize_selection()
    for stage in STAGES:
        z = evaluate(stage, choices[stage]["step"], "all", "test")
        lock_spec(RUN / "analysis" / (stage + ".json"), detail(z))
        update()
        if stage != STAGES[-1]:
            milestone("test_" + stage, stage + " 시험 1,120회 완료", totals(z))
    values = finish()
    assert len(list((RUN / "evaluation").glob("*/*/records/*.json"))) == 8960
    update()
    assert "최종 해석" in REPORT.read_text()
    info = dict(
        state="complete",
        updated_unix=time.time(),
        report=str(REPORT.relative_to(ROOT)),
        totals=values,
        checkpoints=choices,
        evaluations=8960,
        test=4480,
    )
    state("all", "complete")
    write_json(RUN / "experiment_status.json", info)
    write_json(RUN / "pipeline_status.json", dict(state="complete"))
    notify_progress(RUN)


if __name__ == "__main__":
    LOGS.mkdir(exist_ok=True, parents=True)
    with exclusive(RUN / "supervisor.lock"):
        try:
            main()
        except Exception:
            trace = traceback.format_exc()
            print(trace, flush=True)
            state("failed", "needs_attention", error=trace)
            notify_progress(RUN)
            raise
