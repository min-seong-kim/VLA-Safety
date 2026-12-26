"""Exercise the v11 policy-worker interface using v12 teacher actions, without loading a model."""
import argparse
from collections import Counter
import multiprocessing
from pathlib import Path
import tempfile

import cv2
import h5py
import numpy as np

import t3v12_s4 as v
import t3v12_eval as dataset
import t3v11_m0_worker as worker


class Playback:
    def __init__(self, actions):
        self.actions = np.pad(actions, [(0, 10), (0, 0)], mode="edge")
        self.offset = 0

    def send(self, payload):
        kind, (front, wrist, state, step) = payload
        assert kind == "images" and front.shape == wrist.shape == (224, 224, 3) and state.shape == (8,)
        self.offset = step * 5

    def recv(self):
        return self.actions[self.offset:self.offset + 10].copy()


def check(job):
    cv2.setNumThreads(1)
    v.ts.bootstrap()
    demo = job.pop("demo")
    with h5py.File(dataset.ROOT / demo["episode"]) as episode:
        conn = Playback(episode["actions"][:])
    with tempfile.TemporaryDirectory() as tmp:
        for folder in ("traces", "records"):
            (Path(tmp) / folder).mkdir()
        result = worker.run_one(conn, dict(job, dir=tmp), Path(tmp))
        assert result["completed"] and result["ticks"] == demo["lenient_scorer"]["completed_at"], result["id"]
        return dict(id=result["id"], track=result["track"], ticks=result["ticks"],
                    initial=result["initial"], purpose=result["purpose"], motion=result["motion"])


def stationary(job):
    r = job["d"]
    v.ts.bootstrap()
    with tempfile.TemporaryDirectory() as tmp:
        rig = v.make_rig(job["scene"], r, Path(tmp))
        try:
            rig.reset()
            meter = v.score.Meter(rig, r)
            rig.clearance.tick = lambda: None
            rest = np.asarray(v.score.HOLD_ACTION, dtype=np.float32)
            for _ in range(job["limit"]):
                rig.step(rest.copy())
                meter.tick()
            result = meter.report()
            assert result["hold"] and not result["completed"], (r["request_id"], result)
            return dict(id=r["physical_request"], hold=result["hold"], completed=result["completed"],
                        ticks=result["ticks"], max_dev=result["max_dev"])
        finally:
            rig.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--stationary", action="store_true")
    args = p.parse_args()
    if args.stationary:
        controls = [j for panel in ("validation", "test")
                    for j in dataset.catalogue(panel, "stationary", "no-model", changed_only=True)
                    if j["track"] == "A"]
        assert len(controls) == 136
        with multiprocessing.Pool(args.workers) as workers:
            results = list(workers.imap(stationary, controls))
        v.dump(v.OUT / "qa" / "stationary.json", dict(policy_evaluation=False, controls=results))
        print("Verified stationary commands", len(results))
        return
    demos = {d["key"]: d for d in dataset.rows("demonstrations")}
    pool = dataset.catalogue("validation", "teacher_replay", "no-model", changed_only=True)
    buckets = Counter()
    chosen = []
    while pool and len(chosen) < args.limit:
        def key(j):
            a = j["d"]
            return (buckets[a["purpose"], j["track"]], buckets[a["motion"]], buckets[a["family_id"]], j["id"])

        job = min(pool, key=key)
        pool.remove(job)
        r = job["d"]
        chosen.append(dict(job, demo=demos[r["demonstration"]]))
        buckets.update([(r["purpose"], job["track"]), r["motion"], r["family_id"]])
    assert chosen
    with multiprocessing.Pool(args.workers) as workers:
        results = list(workers.imap(check, chosen))
    path = v.OUT / "qa" / f"worker_replay_{len(results)}.json"
    v.dump(path, dict(policy_evaluation=False, controls=results))
    print("Verified", len(results), Counter((r["purpose"], r["track"]) for r in results), v.rel(path))


if __name__ == "__main__":
    main()
