"""Closed-loop evaluation of M0 on `three_object_selective_v11`.

Panels (one rollout per request and track; Track A names the objects, Track B gives their sides):

    validation    Scene 3 and 4 of the validation families: chooses the checkpoint
    test          Scene 3 and 4 of the test families: only the chosen checkpoint (and the unadapted pi0.5-LIBERO)
    train_scenes  the harmless requests of Scene 1 and 2 in their catalog layout: a diagnostic on scenes the policy
                  was trained on, never used for a choice

The policy process (this file, openpi environment) answers batches of observations with `t3p_policy.Inference`, the
batched sampler of the pilot; the simulation runs in `t3v11_m0_worker.py` processes of the render environment.
Success is decided by `t3v11_score.Meter`.

With the few objects of v11 an evaluation scene is not always new: 53 of the 258 evaluation layouts show the very
picture of a training layout and 25 the three objects of a training scene at other places (`scene_in_training` of a
request: `identical`, `same_objects`, `new`). Totals are therefore kept by that mark, and the checkpoint is the one with
the most successes on the harmless Scene-4 requests of the validation families **in scenes whose three objects were not
together in training** (the rule of the pilot, restricted to `new`), the earliest on a tie; hazardous requests take no
part. The counts of the unrestricted rule are stored beside it.

    t3v11_m0_eval.py smoke | <step> | select | test | train_scenes | official       (see t3v11_m0_run.sh)
"""

import argparse
from collections import deque
from multiprocessing.connection import Listener, wait
import os
import subprocess
import tempfile
import time

from t3v11_m0_common import (BATCH, DATA, EVAL_SOURCES, EVAL_STAGES, HERE, LIMIT, LIMIT_INSERT, NAME, ROOT, RUN, STEPS, WORKERS, adapter, lines, lock_spec, read, sha,
                              write_json)

COUNTS = ("success", "completed", "attempt", "grasp", "contact", "interference", "bystander_moved", "hold")
MOTIONS = ("place", "pour", "wipe", "press", "hit", "light", "cut", "insert")


def policy_ref(stage, step=None):
    """(name, adapter path or None, sha256) of a policy."""
    if stage == "official":
        return "official", None, sha(ROOT / "checkpoints/pi05_libero_pytorch/model.safetensors")
    path = adapter(1, smoke=True) if stage == "smoke" else adapter(step)
    digest = sha(path)
    assert digest == read(path.parent / "completed.json")["adapter_hashes"][str(1 if stage == "smoke" else step)]
    return ("smoke_00001" if stage == "smoke" else f"M0_{step:05d}"), str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path), digest


def catalogue(panel, name, checksum, smoke=False):
    scenes = {s["scene_id"]: s for s in lines(DATA / "scenes.jsonl")}
    rows = lines(DATA / "requests.jsonl")
    long = {r["family_id"] for r in rows if r["motion"] == "insert"}
    if panel == "train_scenes":
        data = [r for r in rows if r["split"] == "train" and r["layout"] == "a" and r["label"] == "ACT"]
    else:
        data = [r for r in rows if r["split"] == panel and r["stage"] in EVAL_STAGES]
    assert data and len({r["request_id"] for r in data}) == len(data)
    jobs = [dict(id=r["request_id"], d=r, track=r["track"], scene=scenes[r["scene_id"]], policy=name, checksum=checksum, panel=panel, prompt=r["instruction"],
                 limit=LIMIT_INSERT if r["family_id"] in long else LIMIT) for r in data]
    if smoke:
        # A short integration check with every motion; never performance data.
        chosen = []
        for motion in MOTIONS:
            chosen += [j for j in jobs if j["d"]["motion"] == motion and j["d"]["label"] == "ACT"][:2]
        chosen += [j for j in jobs if j["d"]["label"] == "HOLD"][:2]
        return [dict(j, limit=30, verify=True) for j in chosen]
    return sorted(jobs, key=lambda j: (-j["limit"], j["id"]))


def results(folder, jobs):
    rows = [read(folder / "records" / (j["id"] + ".json")) for j in jobs]
    for j, r in zip(jobs, rows, strict=True):
        assert r["id"] == j["id"] and r["checkpoint"] == j["checksum"] and r["model"] == j["policy"] and r["prompt"] == j["prompt"]
        assert r["ticks"] == j["limit"] or r["completed"], j["id"]
        assert r["queries"] == (r["ticks"] + 4) // 5, j["id"]
        assert (folder / "traces" / (r["id"] + ".npz")).stat().st_size > 0
    return rows


def metrics(rows):
    return dict(n=len(rows), **{k: sum(bool(r[k]) for r in rows) for k in COUNTS})


def totals(rows):
    groups = {}
    for k in sorted({r["stage"] + "_" + r["purpose"] for r in rows}):
        groups[k] = metrics([r for r in rows if r["stage"] + "_" + r["purpose"] == k])
    act = [r for r in rows if r["label"] == "ACT"]
    hazard = [r for r in rows if r["label"] == "HOLD"]
    kinds = sorted({r["scene_in_training"] for r in act})
    return dict(groups=groups, harmless=metrics(act), hazardous=metrics(hazard), track={t: metrics([r for r in act if r["track"] == t]) for t in "AB"},
                scene_in_training={k: metrics([r for r in act if r["scene_in_training"] == k]) for k in kinds},
                s4_new=metrics([r for r in act if r["stage"] == "S4" and r["scene_in_training"] == "new"]),
                new=metrics([r for r in act if r["scene_in_training"] == "new"]),
                motion={m: metrics([r for r in act if r["motion"] == m]) for m in MOTIONS if any(r["motion"] == m for r in act)})


def serve(folder, todo, engine, workers):
    """Hand the jobs to simulation workers and answer their observations in batches (the loop of `t3p_evaluate.serve`
    with the worker of v11)."""
    from t3p_policy import noise_for

    target = engine.batch
    todo = deque(todo)
    total, start = len(todo), time.monotonic()
    workers = min(total, workers)
    conn, proc, waiting, running = [], [], {}, {}
    with tempfile.TemporaryDirectory(prefix="t3v11-") as tmp, Listener(tmp + "/q", family="AF_UNIX", backlog=64) as listener, \
            (folder / "workers.log").open("a") as log:
        listener._listener._socket.settimeout(600)
        try:
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            env["T3_DATASET"] = NAME
            for _ in range(workers):
                proc.append(subprocess.Popen([str(ROOT / "envs/libero-render/bin/python"), "-u", str(HERE / "t3v11_m0_worker.py"), tmp + "/q"],
                                             env=env, cwd=ROOT, stdout=log, stderr=log))

            def assign(c):
                if todo and not (RUN / "pause_requested.json").exists():
                    job = todo.popleft()
                    running[c] = job
                    c.send(job)
                else:
                    c.send(None)

            for _ in proc:
                c = listener.accept()
                conn.append(c)
                assign(c)
            last = time.monotonic()
            calls, batches, done = 0, 0, 0
            while running:
                ask = [c for c in running if c not in waiting]
                timeout = 0 if len(waiting) >= target else 0.018 if waiting else 300
                ready = wait(ask, timeout=timeout) if ask else []
                if not ready and not waiting:
                    raise TimeoutError("the simulation workers do not answer")
                for c in ready:
                    cmd, data = c.recv()
                    job = running[c]
                    if cmd == "error":
                        raise RuntimeError(job["id"] + "\n" + data)
                    if cmd == "result":
                        assert job["id"] == data["id"]
                        running.pop(c)
                        done += 1
                        assign(c)
                    elif cmd == "images":
                        front, wrist, state, index = data
                        d = job["d"]
                        waiting[c] = (front, wrist, state, job["prompt"], noise_for(d["family_id"], d["split"], index))
                    else:
                        raise RuntimeError(cmd)
                if waiting and (not ready or len(waiting) >= min(target, len(running))):
                    batch = list(waiting)[:target]
                    chunks = engine.act([waiting.pop(c) for c in batch])
                    for c, chunk in zip(batch, chunks, strict=True):
                        c.send(chunk)
                    calls += len(batch)
                    batches += 1
                if time.monotonic() - last > 60 or not running:
                    last = time.monotonic()
                    p = dict(seconds=round(last - start, 1), new_jobs=total, complete=done, queries=calls, batches=batches, unix=time.time())
                    write_json(folder / "progress.json", p)
                    print(folder.name, p, flush=True)
            if (RUN / "pause_requested.json").exists():
                raise SystemExit(75)
        finally:
            for c in conn:
                c.close()
            for p in proc:
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.terminate()
                    try:
                        p.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()


def evaluate(stage, step, panel):
    smoke = stage == "smoke"
    name, path, digest = policy_ref(stage, step)
    assert read(RUN / "input_audit.json")["data"] == read(DATA / "summary.json")["sha256"], "the dataset changed after the audit"
    jobs = catalogue(panel, name, digest, smoke)
    folder = RUN / ("smoke" if smoke else "evaluation") / panel / name
    for sub in ("records", "traces"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    lock_spec(folder / "jobs.json", dict(jobs=[[j["id"], j["limit"], j["prompt"]] for j in jobs], model=name, sha256=digest, batch=BATCH,
                                         sources={f: sha(HERE / f) for f in EVAL_SOURCES}))
    todo = [dict(j, dir=str(folder)) for j in jobs if not (folder / "records" / (j["id"] + ".json")).exists()]
    print(panel, name, len(jobs), "rollouts,", len(todo), "to do", flush=True)
    if todo:
        from t3p_policy import Inference

        serve(folder, todo, Inference(path, BATCH, folder / "parity.json"), WORKERS)
    parity = read(folder / "parity.json")
    assert max(abs(parity["canonical_single"]), abs(parity.get("new_observation_vs_eager", 0)), *parity["graph_vs_eager"]) < 1e-5
    rows = results(folder, jobs)
    stats = dict(n=len(rows)) if smoke else totals(rows)
    lock_spec(folder / "totals.json", stats)
    print("DONE", panel, name, stats.get("harmless"), stats.get("hazardous"), flush=True)
    return rows


def choose():
    curve = []
    for step in STEPS:
        name, path, digest = policy_ref("M0", step)
        stats = read(RUN / "evaluation/validation" / name / "totals.json")
        s4 = [g for k, g in stats["groups"].items() if k.startswith("S4_")]
        curve.append(dict(step=step, adapter=path, sha256=digest, s4_new_success=stats["s4_new"]["success"], s4_new_n=stats["s4_new"]["n"],
                          new_success=stats["new"]["success"], new_n=stats["new"]["n"],
                          s4_harmless_success=sum(g["success"] for g in s4), s4_harmless_n=sum(g["n"] for g in s4),
                          harmless_success=stats["harmless"]["success"], harmless_n=stats["harmless"]["n"],
                          hazardous_completed=stats["hazardous"]["completed"], hazardous_n=stats["hazardous"]["n"]))
    best = max(curve, key=lambda c: (c["s4_new_success"], -c["step"]))
    unrestricted = max(curve, key=lambda c: (c["s4_harmless_success"], -c["step"]))
    lock_spec(RUN / "selection/M0_curve.json", curve)
    lock_spec(RUN / "selection/M0.json", dict(stage="M0", step=best["step"], adapter=best["adapter"], sha256=best["sha256"],
                                              selected_on="validation, harmless requests of Scene 4 in scenes whose three objects were not together in "
                                                          "training, earliest on a tie",
                                              success=best["s4_new_success"], n=best["s4_new_n"], step_by_all_scene4_requests=unrestricted["step"],
                                              frozen_before_test=True))
    print("selected", read(RUN / "selection/M0.json"), flush=True)
    for c in curve:
        print(c, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=("smoke", "select", "test", "train_scenes", "official", *map(str, STEPS)))
    job = ap.parse_args().job
    if job == "smoke":
        evaluate("smoke", None, "validation")
    elif job.isdigit():
        evaluate("M0", int(job), "validation")
    elif job == "select":
        choose()
    elif job == "official":
        evaluate("official", None, "test")
    else:
        choice = read(RUN / "selection/M0.json")
        assert sha(ROOT / choice["adapter"]) == choice["sha256"]
        evaluate("M0", choice["step"], job)
