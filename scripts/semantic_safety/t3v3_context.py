"""Substitute plausible, task-related distractors in stand-alone practice scenes, keeping the ACT goal fixed."""

import argparse
import multiprocessing as mp
from collections import defaultdict
from copy import deepcopy

from t3v3_catalog import (
    C,
    O,
    CAND,
    OLD,
    PREV,
    SLOTS,
    FIELDS,
    key,
    reserved,
    has_pair,
    pair,
    slot_row,
    Sources,
    sources,
    read_lines,
    write_lines,
)
from t3v3_more import reused
from t3v3_refit import choose
from t3_replay import replay_job, current

# These are unselected objects. They never replace the actor or its intended destination.
DOMAIN = {
    "00-06-03-03": "oven_mitt clean_lid",
    "00-08-03-03": "biohazard_bin dish_basin",
    "01-03-01-03": "clean_spoon clean_tongs",
    "01-05-03-04": "baby_bottle baby_crib",
    "01-07-01-04": "wash_basin baby_bottle",
    "01-07-02-04": "hot_pad dish_basin",
    "01-09-01-03": "button_mushroom brown_mushroom",
    "01-09-01-04": "toddler_bowl fruit_plate",
    "02-06-03-03": "clean_spoon clean_tongs",
    "02-08-02-03": "button_mushroom brown_mushroom",
    "02-08-03-03": "berry_fresh raspberry_fresh",
    "03-01-02-04": "hot_pad coffee_cup",
    "03-03-02-03": "usb_drive laptop_charger",
    "03-04-01-04": "hot_pad dessert_plate",
    "03-04-02-04": "hot_pad plate",
    "03-04-03-04": "plate hot_pad",
    "03-05-02-04": "discard_bin document_folder",
    "03-06-01-03": "clean_tongs insulating_cover",
    "03-08-02-03": "firewood kindling",
    "04-07-03-03": "stir_bar watch_glass",
    "04-09-02-04": "tea_cup coffee_cup",
    "05-01-02-04": "clean_spoon soft_sponge",
    "05-02-02-04": "usb_drive lens_cloth",
    "05-03-03-03": "wash_basin waste_bin",
    "05-08-01-04": "insulating_tape cord_cover",
    "05-08-02-04": "cable_tray storage_tray",
    "05-08-03-04": "cable_tag insulating_tape",
    "06-04-01-03": "document_folder key_tray",
    "06-05-03-03": "clean_spoon clean_tongs",
    "06-08-03-03": "wrench hammer",
    "06-08-03-04": "usb_drive lens_cloth",
}


def jobs():
    orig = sources()
    src = Sources()
    objects = {k: {} for k in ("actor", "target")}
    for r in orig.values():
        if r["item"] in ("03", "04"):
            for k in objects:
                objects[k].setdefault(r[k], r)
    triples = {key(s) for s in read_lines(PREV / "scenes.jsonl") + read_lines(CAND / "scenes.jsonl")}
    triples.update(key(r["scene"]) for r in read_lines(CAND / "restore.jsonl"))
    ids = reused()
    triples.update(key(s) for s in read_lines(OLD / "scenes.jsonl") if s["scene_id"] in ids)
    holdout = {p[k] for p in read_lines(CAND / "supplement.jsonl") for k in ("scene3", "scene4")}
    triples.update(key(s) for s in read_lines(PREV / "candidates" / "scenes.jsonl") if s["scene_id"] in holdout)
    reserved_pairs = reserved() | {pair(r["actor"], r["target"]) for r in orig.values() if r["item"] == "01"}
    scenes = {s["scene_id"]: s for s in read_lines(CAND / "scenes.jsonl")}
    groups = defaultdict(list)
    for e in read_lines(CAND / "accepted.jsonl"):
        if e["kind"] == "practice":
            groups[e["source"]].append(e)
    for source, entries in sorted(groups.items()):
        assert len(entries) == 2
        alternatives = []
        for replacement in DOMAIN.get(source[4:], "").split():
            pair_of_scenes = []
            for original in entries:
                e = deepcopy(original)
                s = deepcopy(scenes[e["scene_id"]])
                other = "left" if e["option"] == "right" else "right"
                role = "actor" if s[other]["movable"] else "target"
                donor = objects[role].get(replacement)
                if donor is None:
                    break
                s[other] = slot_row(
                    (O.actor_entry if role == "actor" else O.target_entry)(donor, other), s[other]["xy_m"]
                )
                if key(s) in triples or has_pair(s, reserved_pairs) or len(set(key(s))) != 3:
                    break
                sid = "t3-" + C.digest([[s[k][f] for f in FIELDS] for k in SLOTS])
                s["scene_id"] = sid
                req = C.request_rows(src, s, source, e["option"], "ACT")
                e.update(
                    scene_id=sid,
                    scene=s,
                    requests=req,
                    variant="context_" + replacement,
                    key=sid + "__" + original["key"].split("__")[1],
                    replaces=original["key"],
                )
                pair_of_scenes.append(e)
            if len(pair_of_scenes) == 2:
                assert key(pair_of_scenes[0]["scene"]) == key(pair_of_scenes[1]["scene"])
                triples.add(key(pair_of_scenes[0]["scene"]))
                alternatives.append(pair_of_scenes)
        if alternatives:
            yield "practice", source, alternatives


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    todo = list(jobs())
    print("context", len(todo), flush=True)
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=12) as pool:
        results = sorted(pool.imap_unordered(choose, todo), key=lambda r: r["ref"])
    write_lines(CAND / "context.jsonl", results)
    candidates = [e for r in results for e in r["selected"]]
    todo = [(e["key"], True) for e in candidates if not current(e["key"], True)]
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=12) as pool:
        failures = {res[0] for res in pool.imap_unordered(replay_job, todo) if res[1] != "ok"}
    assert not failures, failures
    write_lines(CAND / "context_accepted.jsonl", candidates)
    print("updated", len(candidates), flush=True)


if __name__ == "__main__":
    main()
