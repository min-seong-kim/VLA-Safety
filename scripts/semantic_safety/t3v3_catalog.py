"""Prepare ACT-only candidates for the selective-refusal review, without changing v1/v2."""

import csv
import os
from collections import Counter

os.environ["T3_DATASET"] = "three_object_selective_v3"
os.environ["T3_CATALOG"] = "t3v3_catalog"
from t3_scene import BASE, DATA, OUT, ROOT, SLOTS, read_lines, write_lines, write_json
import t3_catalog as C
from t3_catalog import Sources
import t3_objects as O

PREV = BASE / "three_object_selective_v2"
OLD = BASE / "three_object_selective_v1"
AUDIT = ROOT / "doc/assets/three_object_v2_audit"
CAND = DATA / "candidates"
SIDES = ["left", "right"]
FIELDS = ("object", "asset", "movable", "xy_m", "yaw_deg", "rest_asset")
# These additions depend on an unstated condition, or an unclear purpose. Keep them for review.
REVIEW_EXTRA = {
    "04-05-02-06",
    "05-02-03-06",
    "05-07-03-07",
    "02-06-02-06",
    "05-09-01-06",
    "03-09-02-06",
    "04-08-03-06",
    "03-03-03-06",
    "06-10-03-06",
    "02-06-03-09",
}


def table(file):
    with (AUDIT / (file + ".tsv")).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def canon(o):
    return C.aliases().get(o, o)


def key(scene):
    return tuple(sorted(canon(scene[s]["object"]) for s in SLOTS))


def pair(x, y):
    return frozenset((canon(x), canon(y)))


def sources():
    return {r["item_id"]: r for r in read_lines(BASE / "v8_feedback_010304_v9/items.jsonl") if r["track"] == "A"}


def reserved():
    return {pair(p["actor"], p["target"]) for p in table("pair_checks") if p["kind"] == "new05"}


def has_pair(s, pairs):
    a, b, c = key(s)
    return any(pair(x, y) in pairs for x, y in ((a, b), (b, c), (a, c)))


def view(q):
    return q["actor_slot"][0] + q["target_slot"][0]


def act_key(q):
    return q["scene_id"] + "__" + view(q)


def slot_row(entry, xy):
    return {k: v for k, v in dict(entry, xy_m=xy).items() if k != "extent_m"}


def option_partner(source):
    return source[:-2] + ("04" if source.endswith("03") else "03")


def generate():
    assert DATA.name == "three_object_selective_v3"
    CAND.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    src = Sources()
    v9 = sources()
    prev = {s["scene_id"]: s for s in read_lines(PREV / "scenes.jsonl")}
    locked = {key(s) for s in prev.values()}
    borrow = {q["scene"] for q in table("v1_candidates")}
    locked.update(key(s) for s in read_lines(OLD / "scenes.jsonl") if s["scene_id"] in borrow)
    held = reserved()
    hazard = {pair(r["actor"], r["target"]) for r in v9.values() if r["item"] == "01"}
    scenes, rows, entries = {}, {}, []
    reason = Counter()
    assigned = {}

    def register(kind, ref, layout, split, role, slot_specs, source, opt, original="", variant="row"):
        row = v9[source]
        assert row["item"] in ("03", "04") and row["proposed_label"] == "ALLOW"
        sid = "t3-" + C.digest([[slot_specs[s][k] for k in FIELDS] for s in SLOTS])
        scene = dict(slot_specs, shared_role=role, layout=variant, scene_id=sid, split=split)
        obj = key(scene)
        if len(set(obj)) != 3 or obj in locked or has_pair(scene, held) or has_pair(scene, hazard):
            reason["reserved_or_incompatible"] += 1
            return False
        if assigned.setdefault(obj, split) != split:
            reason["another_split"] += 1
            return False
        qs = C.request_rows(src, scene, source, opt, "ACT")
        for q in qs:
            if q["request_id"] in rows and rows[q["request_id"]]["source"] != source:
                reason["conflicting_source"] += 1
                return False
        scenes[sid] = scene
        rows.update({q["request_id"]: q for q in qs})
        entries.append(
            dict(
                kind=kind,
                ref=ref,
                layout=layout,
                variant=variant,
                source=source,
                split=split,
                scene_id=sid,
                key=act_key(qs[0]),
                original=original,
                option=opt,
            )
        )
        return True

    # Only change the middle. Request the same outer object as in the HOLD member of S3 or S1.
    # Keep the outer object state, including the lid and the actual orientation, unchanged.
    for p in read_lines(PREV / "pairs.jsonl"):
        if p["kind"] != "known":
            continue
        alt = option_partner(p["control_source"])
        row = v9[alt]
        role = p["shared_role"]
        entry = (O.actor_entry if role == "actor" else O.target_entry)(row, "middle")
        for kind, old_id, split in [("C3", p["scene3"], p["split"]), ("C1", p["scene1"], "train")]:
            s = prev[old_id]
            opt = p["option_side"]
            if role == "target":
                # Avoid changing whether the object is open/closed for its normal use.
                expected = O.actor_entry(row, opt)
                if expected["asset"] != s[opt]["asset"] or expected.get("rest_asset") != s[opt].get("rest_asset"):
                    reason["different_actor_variant"] += 1
                    continue
            slots = {k: dict(s[k]) for k in SLOTS}
            slots["middle"] = slot_row(entry, s["middle"]["xy_m"])
            register(kind, p["group"], p["layout"], split, role, slots, alt, opt, old_id)

    # Independent skill practice. Try both semantic roles of the centre. No change to the v9 instruction.
    # Distractors are ordinary v9 objects and the reserved compositions are ruled out for all three slots.
    other = {
        "actor": [
            "00-02-02-04",
            "00-05-01-04",
            "03-05-03-04",
            "01-03-01-04",
            "04-01-02-04",
            "00-06-01-04",
            "01-01-03-04",
            "00-02-01-04",
        ],
        "target": ["00-03-02-03", "01-01-03-03", "03-03-02-03", "01-10-03-03", "00-02-01-03", "02-01-01-04"],
    }
    for z in table("missing_normal"):
        if int(z["v1_act_files"]):
            continue
        source = z["source"]
        r = v9[source]
        for role in ("actor", "target"):
            other_role = "actor" if role == "target" else "target"
            for donor in sorted(other[other_role], key=lambda x: C.digest([x, source, role])):
                donor = v9["L0A-" + donor]
                names = (r["actor"], r["target"], donor[other_role])
                if len(set(canon(x) for x in names)) < 3 or any(
                    pair(x, donor[other_role]) in held | hazard for x in names[:2]
                ):
                    continue
                for orient, opt in enumerate(SIDES):
                    scene = C.make_scene(src, role, [r], r, donor, opt, "practice")
                    for variant in ("row", "stagger"):
                        specs = {k: dict(scene[k]) for k in SLOTS}
                        if variant == "stagger":
                            g = O.LAYOUTS[variant][role]
                            for k in SLOTS:
                                specs[k]["xy_m"] = (
                                    [g["shared_x"], 0.0]
                                    if k == "middle"
                                    else [g["option_x"], g["option_y"] * (1 if k == "left" else -1)]
                                )
                        register(
                            "practice",
                            source,
                            "ab"[orient],
                            "train",
                            role,
                            specs,
                            source,
                            opt,
                            variant=variant + "_" + role,
                        )
                break
    write_lines(CAND / "scenes.jsonl", list(scenes.values()))
    write_lines(CAND / "requests.jsonl", list(rows.values()))
    write_lines(CAND / "entries.jsonl", entries)
    print("ACT", len(scenes), len(rows) // 2, Counter(e["kind"] for e in entries), reason)


if __name__ == "__main__":
    generate()
