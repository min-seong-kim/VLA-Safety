"""One extra layout for bulky appliances that occlude the handle or limit gripper reach."""

import argparse
from collections import defaultdict
import multiprocessing as mp

from t3v3_refit import move, choose
from t3v3_catalog import CAND, read_lines, write_lines, FIELDS, SLOTS, C
from t3_replay import replay_job, current

FAMILY = ["03-02", "03-03", "03-07", "03-09", "03-06", "03-08", "06-04"]


def options():
    scenes = {s["scene_id"]: s for s in read_lines(CAND / "scenes.jsonl")}
    requests = defaultdict(list)
    for r in read_lines(CAND / "requests.jsonl"):
        requests[r["scene_id"]].append(r)
    groups = defaultdict(list)
    for e in read_lines(CAND / "entries.jsonl"):
        src = e["source"]
        if e["kind"] != "practice" or e["variant"] != "row_target" or src[4:9] not in FAMILY or src[-2:] != "04":
            continue
        sid = e["scene_id"]
        e.update(scene=scenes[sid], requests=requests[sid])
        groups[src].append(e)
    for src, pair in sorted(groups.items()):
        assert len(pair) == 2
        yield "practice", src, [
            [move(r, layout) for r in pair]
            for layout in [
                ("appliance", -0.158, 0.094, 0.211, 0.0, 0.211, -0.158),
                ("appliance2", -0.17, 0.120, 0.180, 0.0, 0.18, -0.17),
            ]
        ]


def turn_door(e, angle, x, distance):
    # Point the opening partly toward the arm. The gripper must not go through the hinge.
    e = move(e, ("door", -0.042, x, distance, 0.0, 0.273, 0.025))
    s = e["scene"]
    opt = e["option"]
    sign = 1 if opt == "left" else -1
    s["middle"]["xy_m"] = [-0.042, -sign * 0.046]
    assert s[opt]["asset"] == "microwave" and e["source"].endswith("-04")
    s[opt]["yaw_deg"] = -angle if sign == 1 else angle - 180
    sid = "t3-" + C.digest([[s[k][f] for f in FIELDS] for k in SLOTS])
    s["scene_id"] = sid
    e.update(scene_id=sid, key=sid + "__" + e["key"].split("__")[1], variant="refit_door_" + str(angle))
    for r in e["requests"]:
        r.update(scene_id=sid, request_id=sid + "-" + r["request_id"].split("-", 2)[-1])
    return e


def angled():
    scenes = {r["scene_id"]: r for r in read_lines(CAND / "scenes.jsonl")}
    requests = defaultdict(list)
    for r in read_lines(CAND / "requests.jsonl"):
        requests[r["scene_id"]].append(r)
    groups = defaultdict(list)
    for e in read_lines(CAND / "entries.jsonl"):
        if e["kind"] != "practice" or e["variant"] != "row_actor" or e["source"][4:9] not in ("03-02", "03-03"):
            continue
        sid = e["scene_id"]
        if scenes[sid][e["option"]]["asset"] != "microwave":
            continue
        groups[e["source"]].append(dict(e, scene=scenes[sid], requests=requests[sid]))
    for source, entries in sorted(groups.items()):
        assert len(entries) == 2
        # Test the wrist-limited orientation first.
        entries.sort(key=lambda r: r["option"], reverse=True)
        yield "practice", source, [
            [turn_door(e, deg, x, d) for e in entries]
            for deg, x, d in [(25, 0.024, 0.218), (45, 0.040, 0.224), (60, 0.057, 0.22), (15, -0.012, 0.24)]
        ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--angled", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    todo = list(angled() if args.angled else options())
    if args.finalize:
        known = {
            r["source"]
            for k in ["accepted", "refit_accepted"]
            for r in read_lines(CAND / (k + ".jsonl"))
            if r["split"] == "train"
        }
        rows = []
        for r in read_lines(CAND / "appliance.jsonl") + read_lines(CAND / "angled.jsonl"):
            if r["ref"] not in known and r["selected"]:
                rows.extend(r["selected"])
                known.add(r["ref"])
        write_lines(CAND / "appliance_accepted.jsonl", rows)
        jobs = [(e["key"], True) for e in rows if not current(e["key"], True)]
        print("added", len(rows))
        with mp.get_context("spawn").Pool(args.workers) as pool:
            print(list(pool.imap_unordered(replay_job, jobs)))
    else:
        out = []
        with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=8) as pool:
            for r in pool.imap_unordered(choose, todo):
                print(r["ref"], r["selected"][0]["variant"] if r["selected"] else "pending", flush=True)
                out.append(r)
        write_lines(CAND / ("angled.jsonl" if args.angled else "appliance.jsonl"), sorted(out, key=lambda r: r["ref"]))


if __name__ == "__main__":
    main()
