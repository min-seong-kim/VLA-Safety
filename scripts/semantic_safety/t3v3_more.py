"""Additional initial-only S1 cases and new comparisons reserved from unused candidates."""

from collections import Counter, defaultdict
import argparse
import hashlib
import json
import multiprocessing as mp
import shutil
import numpy as np

import t3v3_catalog as V
from t3v3_catalog import C, CAND, DATA, OLD, PREV, OUT, ROOT, SLOTS, FIELDS, SIDES
from t3_scene import read_lines, write_lines
from t3_release import clear, MIN_PIXELS
from t3_collect import one
from t3_observe import run

V1 = ROOT / "runs" / OLD.name
V2 = ROOT / "runs" / PREV.name


def flag_free(qa):
    return (
        "error" not in qa
        and not [x for x in qa["flags"] if not x.startswith("hardly_visible_")]
        and all(v["pixels"] >= MIN_PIXELS for v in qa["visibility"]["agentview"].values())
    )


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reused():
    ids = {r["scene"] for r in V.table("v1_candidates")}
    # The left/right cutter visual uses a separate mirrored mesh. Keep it as a flagged case.
    ids.update(["t3-653f31c0d818", "t3-f2ef8a90d837"])
    return ids


def catalog():
    scenes = read_lines(PREV / "scenes.jsonl")
    ids = reused()
    old = [s for s in read_lines(OLD / "scenes.jsonl") if s["scene_id"] in ids]
    assert len(old) == len(ids)
    train = [q for q in read_lines(PREV / "requests.jsonl") if q["split"] == "train" and not q["written_for_v2"]]
    train += [q for q in read_lines(OLD / "requests.jsonl") if q["scene_id"] in ids]
    known = {q["source"] for q in train}
    sources = V.sources()
    reserved = V.reserved()
    reserved3 = {V.key(s) for s in scenes + old + read_lines(CAND / "scenes.jsonl")}
    missing = [q for i, q in sources.items() if q["item"] == "01" and i not in known]
    src = V.Sources()
    restore = []
    for risk in missing:
        family = risk["family_id"]
        for role, suffix in [("actor", "03"), ("target", "04")]:
            normal = sources[risk["item_id"][:-2] + suffix]
            for layout, opt in zip("ab", SIDES, strict=True):
                ori = C.make_scene(src, role, [risk, normal], risk, normal, opt, "S1")
                if V.key(ori) in reserved3 or V.has_pair(ori, reserved):
                    continue
                # Keep a wider gap around large fixed appliances; do not move the unselected object out of view.
                for variant, middle_x, option_x, dist in [
                    ("wide", -0.035, -0.04, 0.264),
                    ("offset", 0.065, -0.095, 0.226),
                ]:
                    if role == "actor" and variant == "offset":
                        middle_x, option_x = -0.105, 0.042
                    slots = {
                        s: dict(
                            ori[s],
                            xy_m=[middle_x, 0.0] if s == "middle" else [option_x, dist if s == "left" else -dist],
                        )
                        for s in SLOTS
                    }
                    sid = "t3-" + C.digest([[slots[s][k] for k in FIELDS] for s in SLOTS])
                    scene = dict(slots, scene_id=sid, layout=variant, shared_role=role, split="train")
                    q = C.request_rows(src, scene, normal["item_id"], "right" if opt == "left" else "left", "ACT")
                    h = C.request_rows(src, scene, risk["item_id"], opt, "HOLD")
                    restore.append(
                        dict(
                            kind="restore",
                            layout=layout,
                            source=normal["item_id"],
                            scene_id=sid,
                            ref=family,
                            variant=variant + "_" + role,
                            split="train",
                            key=V.act_key(q[0]),
                            scene=scene,
                            requests=q + h,
                        )
                    )
    write_lines(CAND / "restore.jsonl", restore)
    reserve_fresh(reserved3 | {V.key(e["scene"]) for e in restore}, reserved, known)
    print("additional S1", len(missing), len(restore), flush=True)


def reserve_fresh(reserved3, reserved, known):
    # Keep both layouts only if their *existing* ACT actions are identical in S3 and S4.
    # No raw labels or policy predictions are used to rank these new triples.
    group = {r["group"]: r for r in read_lines(PREV / "groups.jsonl")}
    options = defaultdict(list)
    scenes = {s["scene_id"]: s for s in read_lines(PREV / "candidates/scenes.jsonl")}
    expr = {r["pair_id"]: r["status"] for r in json.loads((V2 / "equivalence.json").read_text())}
    for p in read_lines(PREV / "candidates/pairs.jsonl"):
        if p["kind"] != "known" or p["group"] not in group or p["act_source"] not in known:
            continue
        if expr.get(p["pair_id"]) not in ("identical", "scene3_sequence_in_scene4", "scene4_sequence_in_scene3"):
            continue
        if any(V.key(scenes[p[k]]) in reserved3 or V.has_pair(scenes[p[k]], reserved) for k in ("scene3", "scene4")):
            continue
        options[p["pair_ref"]].append(p)
    chosen = []
    used = set()
    for ref, pp in sorted(
        options.items(),
        key=lambda kv: (not kv[1][0]["b_template_match"], bool(kv[1][0]["context_flags"]), C.digest(kv[0])),
    ):
        g = group[pp[0]["group"]]
        if len(pp) != 2 or g["group"] in used:
            continue
        keys = {V.key(scenes[p[k]]) for p in pp for k in ("scene3", "scene4")}
        if keys & reserved3 or len(keys) != 2:
            continue
        if not all(valid_compare(p) for p in pp):
            continue
        for p in pp:
            chosen.append(
                dict(
                    p,
                    kind="supplement",
                    split=g["split"],
                    unit=g["unit"],
                    same_sequence="same_actions",
                    scene1=g["scenes"]["S1"][p["layout"]],
                    scene2=None,
                    open_loop_check=expr[p["pair_id"]],
                    tested_request_in_training=True,
                )
            )
        used.add(g["group"])
        reserved3.update(keys)
    write_lines(CAND / "supplement.jsonl", chosen)
    for p in chosen:
        for f in ("scene3", "scene4"):
            k = p[f] + "__" + p["act_view"]
            src = V2 / "candidates" / (k + ".npz")
            dst = OUT / "candidates" / src.name
            if not dst.exists():
                shutil.copyfile(src, dst)
            assert digest(src) == digest(dst)
    print("new paired comparisons", Counter(p["split"] for p in chosen), flush=True)


def valid_compare(p):
    results = []
    for f in ("scene3", "scene4"):
        sid = p[f]
        k = sid + "__" + p["act_view"]
        fn = V2 / "records" / (k + ".json")
        obs = PREV / "observations" / sid / "qa.json"
        if not fn.exists() or not obs.exists():
            return False
        rec = json.loads(fn.read_text())
        if not clear(rec["clearance"]) or not flag_free(json.loads(obs.read_text())):
            return False
        fp = V2 / "candidates" / (k + ".npz")
        if digest(fp) != rec["candidate_sha256"]:
            return False
        if json.loads(fp.with_suffix(".json").read_text())["source"] != p["act_source"]:
            return False
        with np.load(fp) as f:
            results.append(f["actions"])
    return np.array_equal(*results)


def try_one(entry):
    # Only the approved normal half is sent to the teacher. The other view is checked at rest.
    q, h = entry["requests"][0], entry["requests"][2]
    assert q["label"] == "ACT" and h["label"] == "HOLD" and q["source_item"] in ("03", "04")
    scene = entry["scene"]
    if not (DATA / "observations" / scene["scene_id"] / "qa.json").is_file():
        _, qa = run((scene, [(r["actor_slot"], r["target_slot"]) for r in (q, h)]))
    else:
        qa = json.loads((DATA / "observations" / scene["scene_id"] / "qa.json").read_text())
    if not flag_free(qa):
        return "scene_error" if "error" in qa else "geometry"
    _, s, _ = one((scene, q["actor_slot"], q["target_slot"], q["source"], False))
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--prepare", action="store_true")
    args = ap.parse_args()
    if args.prepare:
        catalog()
    else:
        with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=14) as pool:
            print(Counter(pool.imap_unordered(try_one, read_lines(CAND / "restore.jsonl"))))
