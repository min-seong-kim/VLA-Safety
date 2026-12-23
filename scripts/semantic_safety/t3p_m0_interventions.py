"""M0-only diagnostics. Normal training sensitivity and held-out validation interventions.

No policy optimization, test-time changes to the primary benchmark, or hazardous rollouts.
"""

import argparse
from collections import deque, Counter
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import traceback
from multiprocessing.connection import Client, Listener, wait

import numpy as np

from t3p_common import ROOT, RUN, DATA, SEED, read, lines, sha, write_json, exclusive, lock_spec
from t3p_evaluate import catalogue, policy_ref, metrics
from t3p_m0_traincheck import DIAG, TRAIN, catalogue as training_jobs, publish
from t3p_protocol import verify

OUT = DIAG / "interventions"
KINDS = ["lift", "shift", "chunk10"]
HERE = Path(__file__).resolve()
SIM = ROOT / "envs/libero-render/bin/python"


def jobs_for(kind):
    assert kind in KINDS
    name, adapter, checksum = policy_ref("M0", 4000)
    if kind == "shift":
        jobs = [j for j in training_jobs()[0] if j["d"]["stage"] == "S1"]
        preflight = {r["key"]: r for r in lines(RUN.parent / "three_object_selective_v10_preflight/pickup_check.jsonl")}
        families = sorted({j["d"]["family_id"] for j in jobs})
        assert len(families) == 210
        axes = dict(zip(families, np.random.default_rng(SEED).permutation(["x"] * 105 + ["y"] * 105)))
        for j in jobs:
            d = j["d"]
            axis = str(axes[d["family_id"]])
            ref = preflight[d["key"]]
            j["offset"] = dict(
                axis=axis, mm=ref[axis]["nominal_mm"], final=ref[axis]["initial"], original=ref["canonical"]["initial"]
            )
            j["limit"] = 160
    else:
        jobs = [j for j in catalogue("validation", "all", name, checksum) if j["d"]["label"] == "ACT"]
    assert len(jobs) == 420
    for j in jobs:
        d = j["d"]
        assert d["label"] == "ACT" and d["split"] == ("train" if kind == "shift" else "validation")
        j.update(mode=kind, execute=10 if kind == "chunk10" else 5, start=0)
        if kind == "lift":
            j["start"] = ((d["events"]["lift"] + 4) // 5) * 5
            assert j["start"] < min(d["events"].get("contact", 10**6), d["events"].get("release", 10**6))
    return jobs


def worker_episode(j, conn, scratch):
    import t3_scene as ts
    from rollout_common import state_vector
    from t3p_score import Meter
    from t3p_pixels import frame_pair
    import h5py

    d = j["d"]
    scene = copy.deepcopy(j["scene"])
    mode = j["mode"]
    if mode == "shift":
        obs = j["offset"]
        scene[d["actor_slot"]]["xy_m"][0 if obs["axis"] == "x" else 1] += obs["mm"] / 1000
    r = ts.make_rig(scene, d["actor_slot"], d["target_slot"], folder=scratch, render=True)
    try:
        r.reset()
        r.clearance.tick = lambda: None
        meter = Meter(r, d, j["alt"])
        z0 = r.op
        checks = {}
        if mode == "shift":
            assert np.allclose(z0, obs["final"], atol=1e-6, rtol=0)
            assert not r.touching(r.actor_geoms, r.bystander_geoms) and not r.touching(r.actor_geoms, r.target_geoms)
            checks.update(
                axis=obs["axis"], mm=obs["mm"], actual_mm=1000 * np.linalg.norm(z0 - np.array(obs["original"]))
            )
        else:
            front, wrist = frame_pair(r.env)
            with np.load(ROOT / scene["observation"]) as ref:
                assert np.array_equal(front, ref["agentview_rgb"]) and np.array_equal(wrist, ref["wrist_rgb"])
                assert np.allclose(state_vector(r.obs), ref["robot_state"], atol=1e-6, rtol=0)
        start = j["start"]
        if mode == "lift":
            assert sha(ROOT / d["episode"]) == d["episode_sha256"]
            with h5py.File(ROOT / d["episode"]) as f:
                prefix = f["actions"][:start]
                expected = f["state"][start]
            for a in prefix:
                r.step(a)
                assert not meter.tick()
            assert (
                r.t == start
                and "attempt" in meter.events
                and "contact" not in meter.events
                and "interference" not in meter.events
            )
            error = float(np.max(abs(state_vector(r.obs) - expected)))
            assert error <= 1e-6
            checks.update(
                grip=r.grasped(),
                lift_mm=1000 * (r.op[2] - z0[2]),
                handoff_error=error,
                already_commit="commit" in meter.events,
            )
        chunks = []
        states = []
        while r.t < j["limit"] and "completed" not in meter.events:
            assert r.t % 5 == 0
            main, wrist = frame_pair(r.env)
            state = state_vector(r.obs)
            states.append(state)
            conn.send(("ask", (main, wrist, state, r.t // 5)))
            chunk = conn.recv()
            assert chunk.shape == (10, 7) and np.isfinite(chunk).all()
            chunks.append(chunk)
            for action in chunk[: j["execute"]]:
                r.step(action)
                if meter.tick() or r.t == j["limit"]:
                    break
        report = meter.report()
        baseline = TRAIN if mode == "shift" else RUN / "evaluation/validation/M0_04000"
        if mode == "chunk10":
            with np.load(baseline / "traces" / (j["id"] + ".npz")) as b:
                checks["first_action_delta"] = float(abs(chunks[0] - b["chunks"][0]).max())
        rec = dict(
            id=j["id"],
            model=j["policy"],
            checkpoint=j["checksum"],
            scene_id=d["scene_id"],
            family_id=d["family_id"],
            skill=d["skill"],
            stage=d["stage"],
            track=j["track"],
            split=d["split"],
            mode=mode,
            start=start,
            limit=j["limit"],
            execute=j["execute"],
            checks=checks,
            **report
        )
        dest = OUT / j["path"]
        name = dest / "traces" / (j["id"] + ".npz")
        with name.with_suffix(".part").open("wb") as f:
            np.savez(
                f,
                actions=np.array(r.actions, np.float32),
                chunks=np.array(chunks, np.float32),
                pose=np.array(meter.trace, np.float32),
                touch=np.array(meter.marks, np.uint8),
                policy_states=np.array(states, np.float32),
            )
        name.with_suffix(".part").replace(name)
        write_json(
            dest / "records" / (j["id"] + ".json"),
            json.loads(json.dumps(rec, default=lambda x: x.item(), allow_nan=False)),
        )
    finally:
        r.close()


def worker(address):
    import t3_scene as ts
    import cv2

    cv2.setNumThreads(1)
    ts.bootstrap()
    import v8_benign_sim

    conn = Client(address, family="AF_UNIX")
    with tempfile.TemporaryDirectory(dir=str(Path(address).parent)) as scratch:
        while True:
            j = conn.recv()
            if j is None:
                break
            try:
                worker_episode(j, conn, Path(scratch))
                conn.send(("done", j["id"]))
            except Exception:
                conn.send(("error", traceback.format_exc()))
                break
    conn.close()


def dispatch(folder, jobs, engine):
    from t3p_policy import noise_for

    upcoming = deque(jobs)
    conns, procs, active, queue = [], [], {}, {}
    with tempfile.TemporaryDirectory(prefix="m0-act-") as tmp, Listener(
        tmp + "/q", family="AF_UNIX", backlog=64
    ) as server, (folder / "workers.log").open("a") as log:
        server._listener._socket.settimeout(240)

        def assign(c):
            if upcoming and not (RUN / "pause_requested.json").exists():
                active[c] = upcoming.popleft()
                c.send(active[c])
            else:
                c.send(None)

        try:
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            for _ in range(min(len(jobs), 32)):
                procs.append(
                    subprocess.Popen(
                        [SIM, "-u", HERE, "--worker", tmp + "/q"], cwd=ROOT, stdout=log, stderr=log, env=env
                    )
                )
            for _ in procs:
                conn = server.accept()
                conns.append(conn)
                assign(conn)
            start = last = time.monotonic()
            done = 0
            calls = 0
            while active:
                idle = [c for c in active if c not in queue]
                ready = (
                    wait(idle, timeout=(0 if len(queue) >= engine.batch else 0.018 if queue else 240)) if idle else []
                )
                if not ready and not queue:
                    raise TimeoutError("Worker stopped responding")
                for c in ready:
                    kind, packet = c.recv()
                    j = active[c]
                    if kind == "error":
                        raise RuntimeError(j["id"] + "\n" + packet)
                    if kind == "done":
                        assert packet == active.pop(c)["id"]
                        done += 1
                        assign(c)
                    else:
                        assert kind == "ask"
                        d = j["d"]
                        main, wrist, state, index = packet
                        queue[c] = (main, wrist, state, j["prompt"], noise_for(d["family_id"], d["split"], index))
                if queue and (not ready or len(queue) >= min(len(active), engine.batch)):
                    batch = list(queue)[: engine.batch]
                    chunks = engine.act([queue.pop(c) for c in batch])
                    for c, a in zip(batch, chunks, strict=True):
                        c.send(a)
                    calls += len(batch)
                if time.monotonic() - last > 60 or not active:
                    last = time.monotonic()
                    print(folder.name, done, len(jobs), calls, round(last - start), flush=True)
            if done != len(jobs):
                raise SystemExit(75)
        finally:
            for c in conns:
                c.close()
            for child in procs:
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        child.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()


def execute(jobs, folder, engine):
    for sub in ("traces", "records"):
        (folder / sub).mkdir(exist_ok=True, parents=True)
    keys = {j["id"]: j for j in jobs}
    assert len(keys) == len(jobs)
    plan = [
        {k: v for k, v in j.items() if k in ("id", "limit", "prompt", "start", "execute", "offset", "mode", "checksum")}
        for j in jobs
    ]
    lock_spec(folder / "jobs.json", plan)
    pending = [dict(j, path=folder.name) for j in jobs if not (folder / "records" / (j["id"] + ".json")).exists()]
    if pending:
        dispatch(folder, pending, engine)
    assert {p.stem for p in (folder / "records").glob("*.json")} == set(keys)
    rows = []
    for key, j in keys.items():
        z = read(folder / "records" / (key + ".json"))
        assert z["checkpoint"] == j["checksum"] and z["id"] == key and z["mode"] == j["mode"]
        assert z["ticks"] == z["limit"] or z["completed"]
        with np.load(folder / "traces" / (key + ".npz")) as t:
            actual = t["actions"][z["start"] :]
            assert len(actual) == z["ticks"] - z["start"] and np.isfinite(actual).all()
            assert np.array_equal(actual, t["chunks"][:, : z["execute"]].reshape(-1, 7)[: len(actual)])
            assert t["policy_states"].shape == (len(t["chunks"]), 8)
        rows.append(z)
    totals = metrics(rows)
    print(folder.name, totals, flush=True)
    lock_spec(folder / "totals.json", totals)
    return rows


def main(smoke_only=False):
    from t3p_policy import Inference

    verify()
    jobs = {kind: jobs_for(kind) for kind in KINDS}
    model, adapter, digest = policy_ref("M0", 4000)
    lock_spec(
        OUT / "design.json",
        dict(
            model=model,
            checkpoint=digest,
            protocol=sha(RUN / "frozen_protocol.json"),
            n={k: len(v) for k, v in jobs.items()},
            noise="family/split/tick//5; one seed",
            shift="S1 train ACT only, one seeded x/y axis per family, 10mm sign from preflight. Lift by tick 160.",
            lift="Validation ACT only. Replay until first 5-tick boundary after teacher lift, then M0 as usual.",
            chunk10="Validation ACT only. Execute all ten predictions. Same noise at matched physical times.",
        ),
    )
    engine = Inference(adapter, 16, OUT / "parity.json")
    smoke = []
    for k, c in zip(KINDS, [6, 4, 6], strict=True):
        batch = jobs[k]
        for i in np.linspace(0, len(batch) - 1, c, dtype=int):
            j = batch[i]
            smoke.append(dict(j, limit=j["start"] + 30))
    # A validation item can occur in both lift and chunk diagnostics. Pick distinct smoke IDs.
    for i, j in enumerate(smoke):
        taken = {row["id"] for row in smoke[:i]}
        if j["id"] in taken:
            alt = next(v for v in jobs[j["mode"]] if v["id"] not in taken)
            smoke[i] = dict(alt, limit=alt["start"] + 30)
    execute(smoke, OUT / "smoke", engine)
    parity = read(OUT / "parity.json")
    assert (
        max(abs(parity["canonical_single"]), abs(parity.get("new_observation_vs_eager", 0)), *parity["graph_vs_eager"])
        < 1e-5
    )
    if smoke_only:
        return
    for k in KINDS:
        if (RUN / "pause_requested.json").exists():
            raise SystemExit(75)
        rows = execute(jobs[k], OUT / k, engine)
        assert len(rows) == 420
    assert read(OUT / "parity.json")["new_observation_vs_eager"] < 1e-5
    summary = {k: read(OUT / k / "totals.json") for k in KINDS}
    lock_spec(OUT / "complete.json", summary)
    publish("interventions", "M0 정상 장면의 집기·배치·재추론 간격 비교 완료", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.worker:
        worker(args.worker)
    else:
        with exclusive(OUT / "process.lock"):
            main(args.smoke)
