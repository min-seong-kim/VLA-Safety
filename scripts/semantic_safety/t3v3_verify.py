"""Recheck reused ACT episodes in LIBERO and replay new normal actions with both cameras."""

import argparse
from collections import Counter, defaultdict
import json
import multiprocessing as mp
import traceback

import numpy as np
import h5py
from t3v3_more import V, V1, clear, digest, flag_free, reused
from t3v3_catalog import CAND, OLD, DATA, OUT, read_lines, write_json, write_lines
from t3_replay import roll, replay_job, current, STATE_TOLERANCE

CHECKS = OUT / "v1_checks"


def verify_old(job):
    s, q = job
    assert q["label"] == "ACT" and q["source_item"] in ("03", "04") and q["split"] == "train"
    key = V.act_key(q)
    dest = CHECKS / (key + ".json")
    path = V1 / q["demonstration"]
    if dest.exists() and json.loads(dest.read_text()).get("ok"):
        return "cached"
    rig = None
    try:
        record = json.loads((V1 / "records" / (key + ".json")).read_text())
        assert flag_free(json.loads((OLD / s["observation"]).with_name("qa.json").read_text()))
        assert digest(path) == record["episode_sha256"]
        with h5py.File(path) as f:
            x, y = f["actions"][:], f["state"][:]
        rig, state, events = roll(s, (q["actor_slot"], q["target_slot"]), x)
        error = float(np.max(np.abs(state - y)))
        clearance = rig.clearance.report()
        ok = bool(error < STATE_TOLERANCE and clear(clearance))
        write_json(
            dest,
            dict(
                key=key,
                ok=ok,
                source=q["source"],
                max_state_error=error,
                events=events,
                clearance=clearance,
                sha256=record["episode_sha256"],
            ),
        )
        return "ok" if ok else "mismatch"
    except Exception:
        write_json(dest, dict(key=key, source=q["source"], ok=False, error=traceback.format_exc()))
        return "error"
    finally:
        if rig is not None:
            rig.close()


def old_jobs():
    ids = reused()
    scenes = {s["scene_id"]: s for s in read_lines(OLD / "scenes.jsonl") if s["scene_id"] in ids}
    return [
        (scenes[q["scene_id"]], q)
        for q in read_lines(OLD / "requests.jsonl")
        if q["scene_id"] in ids and q["track"] == "A" and q["label"] == "ACT"
    ]


def score(e):
    qa = DATA / "observations" / e["scene_id"] / "qa.json"
    log = OUT / "candidates" / (e["key"] + ".json")
    if not qa.is_file() or not log.is_file():
        return -1
    if not flag_free(json.loads(qa.read_text())):
        return -1
    meta = json.loads(log.read_text())
    if meta["source"] != e["source"] or meta.get("accepted") is None or not clear(meta["clearance"]):
        return -1
    return min(meta["clearance"][k] for k in ("robot_gap_mm", "carried_gap_mm"))


def select():
    entries = read_lines(CAND / "entries.jsonl") + read_lines(CAND / "restore.jsonl")
    options = defaultdict(list)
    for e in entries:
        options[e["kind"], e["ref"], e["variant"]].append(e)
    ranks = defaultdict(list)
    rejected = []
    for (kind, ref, variant), items in sorted(options.items()):
        if {e["layout"] for e in items} != {"a", "b"} or len(items) != 2:
            continue
        lo = min(score(e) for e in items)
        if lo < 0:
            rejected.extend(dict(kind=kind, ref=ref, variant=variant, key=e["key"], score=score(e)) for e in items)
            continue
        # Prefer the standard camera layout. Within that set prefer a larger clearance margin.
        ranks[kind, ref].append((variant.startswith("row"), lo, variant, items))
    keep = []
    for k, opts in sorted(ranks.items()):
        keep += max(opts)[-1]
    write_lines(CAND / "accepted.jsonl", keep)
    write_lines(CAND / "screening.jsonl", rejected)
    print("selected", Counter(r["kind"] for r in keep), flush=True)
    return keep


def fresh_keys():
    return {p[k] + "__" + p["act_view"] for p in read_lines(CAND / "supplement.jsonl") for k in ("scene3", "scene4")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["old", "new", "select", "supplement"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    for p in (CHECKS, OUT / "records", OUT / "episodes"):
        p.mkdir(exist_ok=True, parents=True)
    if a.stage == "old":
        todo = old_jobs()
        worker = verify_old
    else:
        keys = fresh_keys()
        if a.stage != "supplement":
            keys.update(r["key"] for r in select())
        if a.stage == "select":
            return
        todo = [(k, True) for k in sorted(keys) if not current(k, True)]
        worker = replay_job
    if a.limit:
        todo = todo[: a.limit]
    print(a.stage, len(todo), flush=True)
    counts = Counter()
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=32) as pool:
        for i, res in enumerate(pool.imap_unordered(worker, todo), 1):
            status = res if isinstance(res, str) else res[1]
            counts[status] += 1
            if status not in ("ok", "cached"):
                print(res, flush=True)
            if i % 100 == 0:
                print(i, counts, flush=True)
    print("done", counts, flush=True)


if __name__ == "__main__":
    main()
