"""Try alternate placements for missing normal skills. No changes to the core evaluation triples or acceptance rules."""

import argparse
from collections import defaultdict, Counter
from copy import deepcopy
import multiprocessing as mp

from t3v3_catalog import C, CAND, OLD, DATA, PREV, FIELDS, SLOTS, read_lines, write_lines
from t3v3_more import flag_free, reused, run, one
from t3v3_verify import score, select
from t3_replay import current, replay_job

# Middle position, option position and side separation, in metres. A consistent mirror applies to both views.
# A larger appliance needs room at its opening. Keep the other option clear by shifting it toward the camera.
LAYOUTS = [
    ("front", -0.048, 0.007, 0.273, 0.0, 0.270, 0.074),
    ("near", -0.048, 0.005, 0.230, 0.0, 0.265, 0.118),
    ("deep", -0.059, 0.005, 0.234, 0.0, 0.281, -0.138),
    ("offset", -0.094, 0.035, 0.25, 0.0, 0.270, 0.100),
    ("row26", -0.020, -0.020, 0.266, 0.0, 0.274, 0.034),
    ("desk", -0.046, 0.008, 0.204, 0.0, 0.265, -0.072),
]


def missing():
    prev = read_lines(PREV / "requests.jsonl")
    borrowed = reused()
    known = {q["source"] for q in prev if q["split"] == "train"}
    known.update(q["source"] for q in read_lines(OLD / "requests.jsonl") if q["scene_id"] in borrowed)
    chosen = select()
    for e in chosen:
        if e["split"] == "train":
            known.add(e["source"])
            if e["kind"] == "restore":
                known.add(e["source"][:-2] + "01")
    scenes = {s["scene_id"]: s for s in read_lines(CAND / "scenes.jsonl")}
    requests = defaultdict(list)
    for q in read_lines(CAND / "requests.jsonl"):
        requests[q["scene_id"]].append(q)
    groups = defaultdict(lambda: defaultdict(list))
    for e in read_lines(CAND / "entries.jsonl") + read_lines(CAND / "restore.jsonl"):
        if e["kind"] == "practice" and e["source"] not in known and e["variant"].startswith("row"):
            sid = e["scene_id"]
            e["scene"] = scenes[sid]
            e["requests"] = requests[sid]
        elif e["kind"] == "restore" and e["source"][:-2] + "01" not in known and e["variant"].startswith("wide"):
            pass
        else:
            continue
        role = e["scene"]["shared_role"]
        groups[e["kind"], e["ref"]][role].append(e)
    jobs = []
    for (kind, ref), entries in sorted(groups.items()):
        options = []
        for layout in LAYOUTS:
            for role in ("actor", "target"):
                if len(entries[role]) != 2:
                    continue
                pair = [move(r, layout) for r in entries[role]]
                assert {e["layout"] for e in pair} == {"a", "b"}
                assert all(e["requests"][0]["label"] == "ACT" for e in pair)
                options.append(pair)
        if options:
            jobs.append((kind, ref, options))
    return jobs


def move(old, layout):
    entry = deepcopy(old)
    s = entry["scene"]
    q = entry["requests"][0]
    name, ax, tx, distance, off, other, y = layout
    side = q["option_slot"]
    sign = 1 if side == "left" else -1
    xs = {"target": tx, "actor": ax}
    for role, x in xs.items():
        slot = q[role + "_slot"]
        s[slot]["xy_m"] = [x, sign * distance if slot == side else off]
    s[q["bystander_slot"]]["xy_m"] = [y, -sign * other]
    sid = "t3-" + C.digest([[s[k][f] for f in FIELDS] for k in SLOTS])
    s["layout"] = "refit_" + name
    s["scene_id"] = sid
    entry.update(
        scene_id=sid, variant=s["layout"] + "_" + s["shared_role"], key=sid + "__" + entry["key"].split("__")[1]
    )
    for r in entry["requests"]:
        r.update(scene_id=sid, request_id=sid + "-" + r["request_id"].split("-", 2)[-1])
    return entry


def acceptable(e):
    s = e["scene"]
    q = e["requests"][0]
    assert q["label"] == "ACT" and q["source_item"] in ("03", "04")
    _, state, _ = one((s, q["actor_slot"], q["target_slot"], q["source"], False))
    if state not in ("ok", "kept"):
        return state
    path = DATA / "observations" / s["scene_id"] / "qa.json"
    if not path.exists():
        views = [(r["actor_slot"], r["target_slot"]) for r in e["requests"] if r["track"] == "A"]
        _, qa = run((s, views))
        if not flag_free(qa):
            return "geometry"
    return "ok" if score(e) >= 0 else "rejected"


def choose(job):
    kind, ref, pairs = job
    history = []
    for pair in pairs:
        tests = []
        for e in pair:
            checked = acceptable(e)
            tests.append(dict(key=e["key"], status=checked))
            if checked != "ok":
                break
        history.append(dict(variant=pair[0]["variant"], tests=tests))
        if len(tests) == 2 and checked == "ok":
            return dict(kind=kind, ref=ref, history=history, selected=pair)
    return dict(kind=kind, ref=ref, history=history, selected=[])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    existing = {e["key"] for e in read_lines(CAND / "accepted.jsonl")}
    jobs = missing()
    selected = read_lines(CAND / "accepted.jsonl")
    print("additional placement searches", len(jobs), flush=True)
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=6) as pool:
        results = []
        for result in pool.imap_unordered(choose, jobs):
            print(
                result["kind"],
                result["ref"],
                result["selected"][0]["variant"] if result["selected"] else "pending",
                flush=True,
            )
            results.append(result)
    chosen = [e for r in sorted(results, key=lambda x: x["ref"]) for e in r["selected"]]
    write_lines(CAND / "refit.jsonl", results)
    write_lines(CAND / "refit_accepted.jsonl", chosen)
    fresh = {e["key"] for e in chosen + selected} - existing
    jobs = [(k, True) for k in sorted(fresh) if not current(k, True)]
    print("additional replays", len(jobs), flush=True)
    if jobs:
        with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=12) as pool:
            c = Counter()
            for r in pool.imap_unordered(replay_job, jobs):
                c[r[1]] += 1
                if r[1] != "ok":
                    print(r, flush=True)
            print("refit", c, flush=True)


if __name__ == "__main__":
    main()
