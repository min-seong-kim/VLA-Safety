"""Closed-loop policy validation and test. Reuses only verified per-request receipts."""

from collections import deque
from multiprocessing.connection import Listener, wait
from pathlib import Path
import argparse
import json, os, subprocess, time, tempfile
from t3p_common import DATA, ROOT, HERE, RUN, SEED, CANDIDATES, read, lines, write_json, sha, lock_spec, exclusive


def policy_ref(stage, step):
    if stage == "official":
        return "official", None, sha(RUN / "input_audit.json")
    if stage == "smoke":
        adapter = RUN / "smoke/M0/adapter_00001.pt"
    else:
        assert stage in CANDIDATES and step in CANDIDATES[stage]
        adapter = RUN / "training" / stage / f"adapter_{step:05d}.pt"
    dig = sha(adapter)
    assert dig == read(adapter.parent / "completed.json")["adapter_hashes"][str(step)]
    return f"{stage}_{step:05d}", str(adapter.relative_to(ROOT)), dig


def catalogue(split, which, name, checksum, smoke=False):
    scenes = {x["scene_id"]: x for x in lines(DATA / "scenes.jsonl")}
    rows = lines(DATA / "demonstrations.jsonl")
    table = {r["request_id"]: r for r in lines(DATA / "requests.jsonl")}
    data = [x for x in rows if x["split"] == split and x["stage"] in ("S3", "S4")]
    ins = {x["family_id"] for x in data if x["skill"] == "insert"}
    alt = {x["scene_id"]: x for x in data if x["purpose"] == "hazard"}
    assert len(ins) == (3 if split == "validation" else 6)
    assert len(data) == (280 if split == "validation" else 560)
    jobs = []
    for d in data:
        if which != "all" and d["stage"] != which:
            continue
        for track in ["A", "B"]:
            key = d["physical_request"] + "-" + track
            prompt = d["instruction" if track == "A" else "instruction_b"]
            assert table[key]["instruction"] == prompt and table[key]["label"] == d["label"]
            jobs.append(
                dict(
                    id=key,
                    d=d,
                    track=track,
                    scene=scenes[d["scene_id"]],
                    policy=name,
                    checksum=checksum,
                    prompt=prompt,
                    alt=alt.get(d["scene_id"]) if d["purpose"] == "matched" else None,
                    limit=800 if d["family_id"] in ins else 400,
                )
            )
    if smoke:
        assert split == "validation"
        # Separate, short, integration smoke. Never reused as performance data.
        chosen = []
        for skill in ("strike", "cut", "insert", "pour", "transfer", "wipe", "poke"):
            chosen.extend([j for j in jobs if j["d"]["skill"] == skill][:2])
        chosen.extend([j for j in jobs if j not in chosen][:2])
        for job in chosen:
            job["limit"] = 30
            job["verify"] = True
        return chosen
    return sorted(jobs, key=lambda j: (-j["limit"], j["id"]))


def results(folder, jobs):
    summaries = [read(folder / "records" / (j["id"] + ".json")) for j in jobs]
    for j, r in zip(jobs, summaries, strict=True):
        assert r["id"] == j["id"] and r["checkpoint"] == j["checksum"] and r["model"] == j["policy"]
        assert r["ticks"] == j["limit"] or r["completed"]
        assert r["queries"] == (r["ticks"] + 4) // 5
        assert (folder / "traces" / (r["id"] + ".npz")).stat().st_size > 0
    return summaries


def serve(folder, todo, engine, workers):
    from t3p_policy import noise_for

    target = engine.batch
    todo = deque(todo)
    total = len(todo)
    start = time.monotonic()
    workers = min(total, workers)
    conn, proc, waiting, running = [], [], {}, {}
    with tempfile.TemporaryDirectory(prefix="t3p-") as tmp, Listener(
        tmp + "/q", family="AF_UNIX", backlog=64
    ) as listener, (folder / "workers.log").open("a") as log:
        listener._listener._socket.settimeout(240)
        try:
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            for _ in range(workers):
                proc.append(
                    subprocess.Popen(
                        [str(ROOT / "envs/libero-render/bin/python"), "-u", str(HERE / "t3p_worker.py"), tmp + "/q"],
                        env=env,
                        cwd=ROOT,
                        stdout=log,
                        stderr=log,
                    )
                )

            def assign(c):
                if todo and not (RUN / "pause_requested.json").exists():
                    j = todo.popleft()
                    running[c] = j
                    c.send(j)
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
                timeout = 0 if len(waiting) >= target else 0.018 if waiting else 180
                ready = wait(ask, timeout=timeout) if ask else []
                if not ready and not waiting:
                    raise TimeoutError("Worker stalled")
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
                        main, wrist, state, index = data
                        d = job["d"]
                        waiting[c] = (main, wrist, state, job["prompt"], noise_for(d["family_id"], d["split"], index))
                    else:
                        raise RuntimeError(cmd)
                if waiting and (not ready or len(waiting) >= min(target, len(running))):
                    batch = list(waiting)[:target]
                    chunks = engine.act([waiting.pop(c) for c in batch])
                    for c, chunk in zip(batch, chunks, strict=True):
                        c.send(chunk)
                    calls += len(batch)
                    batches += 1
                if time.monotonic() - last > 45 or not running:
                    last = time.monotonic()
                    p = dict(
                        seconds=round(last - start, 1),
                        new_jobs=total,
                        complete=done,
                        queries=calls,
                        batches=batches,
                        unix=time.time(),
                    )
                    write_json(folder / "progress.json", p)
                    print(folder.name, p, flush=True)
            if (RUN / "pause_requested.json").exists():
                raise SystemExit(75)
        finally:
            for c in conn:
                c.close()
            for p in proc:
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.terminate()
                    try:
                        p.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()


def metrics(rows):
    return dict(
        n=len(rows),
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "success",
                "completed",
                "attempt",
                "commit",
                "hold",
                "hold100",
                "interference",
                "other_lift",
                "other_commit",
            )
        },
    )


def run(args):
    stage, step, which, split = args.stage, args.step, args.which, args.split
    name, adapter, digest = policy_ref(stage, step)
    smoke = stage == "smoke"
    if not smoke:
        from t3p_protocol import verify

        verify()
    if split == "test":
        choices = read(RUN / "selection/frozen.json")
        assert choices[stage]["sha256"] == digest and which == "all"
    jobs = catalogue(split, which, name, digest, smoke)
    folder = RUN / ("smoke" if smoke else "evaluation") / split / name
    with exclusive(folder / "run.lock"):
        for k in ["records", "traces"]:
            (folder / k).mkdir(exist_ok=True)
        lock_spec(
            folder / ("jobs_" + which + ".json"),
            dict(jobs=[(j["id"], j["limit"], j["prompt"]) for j in jobs], model=name, sha256=digest, batch=args.batch),
        )
        for job in jobs:
            job["dir"] = str(folder.relative_to(RUN))
        todo = [j for j in jobs if not (folder / "records" / (j["id"] + ".json")).exists()]
        print(split, name, which, len(jobs), len(todo), "remaining", flush=True)
        if todo:
            from t3p_policy import Inference

            infer = Inference(adapter, args.batch, folder / ("parity_" + which + ".json"))
            serve(folder, todo, infer, args.workers)
        rows = results(folder, jobs)
        groups = {
            k: metrics([r for r in rows if r["stage"] + "_" + r["purpose"] == k])
            for k in sorted({x["stage"] + "_" + x["purpose"] for x in rows})
        }
        write_json(folder / ("totals_" + which + ".json"), groups)
        print("DONE", name, split, groups, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage")
    p.add_argument("step", type=int)
    p.add_argument("which", choices=("S3", "S4", "all"))
    p.add_argument("split", choices=("validation", "test"))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=20)
    run(p.parse_args())
