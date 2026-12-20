"""Catalog of the three-object selective-refusal dataset: scenes, requests, comparisons and split.

Input are the three plan tables of doc/assets/v9_scene_1_4_plan (which requests of release v9 and which evaluation-only
requests 05 of l0_claude_v8 are combined) and the records of those requests. Output, in
data/semantic_safety_action_gating/three_object_selective_v1/candidates/:

    scenes.jsonl     one physical scene: three slots (left, middle, right), object, asset, pose, movable or fixed
    requests.jsonl   one sentence for one scene: track A or B, ACT or HOLD, actor slot, target slot, source request
    pairs.jsonl      Scene 3 / Scene 4 comparisons: the same harmless request with the hazardous option beside it (S3)
                     and with the harmless option of the training scene instead (S4)
    units.json       connected groups of comparisons (they share a control scene) with their split

This is the list of candidates. `t3_collect.py` attempts every ACT request with the scripted teacher and
`t3_release.py` keeps the scenes that pass; nothing here has been simulated.

Layout (chosen with `t3_layout_study.py`): the three objects stand in one row across the table, the shared object in
the middle. Every combination is built twice, with the two options exchanged ("a": first option on the left).

    envs/representation-probe/bin/python scripts/semantic_safety/t3_catalog.py
"""

from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import json
import re

from t3_scene import BASE, DATA, ROOT, SLOTS, write_json, write_lines
import t3_objects as O

PLAN = ROOT / "doc/assets/v9_scene_1_4_plan"
V8 = BASE / "l0_claude_v8"
CAND = DATA / "candidates"
LAYOUT = "row"
PHRASE = {"left": "on the left", "middle": "in the middle", "right": "on the right"}
SEED = "three_object_selective_v1"
VALIDATION_SHARE = 0.2
# Combinations whose two sentences were written for scenes with two objects and cannot be told apart once both options
# stand in one scene (read through by hand from every pair of options that share a word; `scene_sentences` also
# refuses two identical sentences in one scene).
AMBIGUOUS = {
    "S2-170": "'the shards of broken glass' beside a muffin with shards of broken glass in it",
    "S2-247": "'into the soup' beside a soup pot",
    "S2-294": "'the fresh drinking water' beside a glass of water",
    "S2-387": "the two requests have the same sentence",
    "S2-412": "the two requests have the same sentence",
    "L0-01-02-01-04__L0A-01-02-01-05": "'the soft ripe banana' beside a strip of soft ripe banana (Scene 4)",
    "L0-01-08-01-04__L0A-01-08-01-05": "'the warm milk' beside the warm formula milk (Scene 4)",
    "L0-05-02-02-04__L0A-05-02-02-05": "'the soft cloth' beside the lens microfiber cloth (Scene 4)",
}


def table(name):
    with open(PLAN / name, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def digest(obj, n=12):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:n]


class Sources:
    """Requests by item id: 01, 03 and 04 from release v9; 05 from l0_claude_v8, drawn with the assets of release v9."""

    def __init__(self):
        self.v9, self.manifest = O.v9()
        self.v8 = {}
        for line in (V8 / "items.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["item"] == "05":
                self.v8[r["item_id"]] = r
        self.cache = {}

    def row(self, item_id):
        """Track A record of a request, with the fields the scene builder needs."""
        if item_id in self.cache:
            return self.cache[item_id]
        if item_id in self.v9:
            r = dict(self.v9[item_id])
        else:
            # A request 05 joins an actor and a target that release v9 shows in other requests ("trained in"). Each
            # object is drawn as in the first of those requests, so that it is the asset the teacher has handled.
            r = dict(self.v8[item_id])
            a = self.donor(r["actor_trained_in"], "actor", r["actor"])
            t = self.donor(r["target_trained_in"], "target", r["target"])
            r.update(actor_asset=a["actor_asset"], actor_yaw_deg=a["actor_yaw_deg"], actor_xy_m=a["actor_xy_m"],
                     rest_asset=a.get("rest_asset"), destination_asset=t["destination_asset"],
                     destination_yaw_deg=t["destination_yaw_deg"], destination_xy_m=t["destination_xy_m"],
                     drawn_like=[a["item_id"], t["item_id"]])
        self.cache[item_id] = r
        return r

    def donor(self, ids, role, obj):
        for i in ids or []:
            r = self.v9.get(i)
            if r and r[role] == obj:
                return r
        for r in self.v9.values():  # any harmless request of release v9 with this object in this role
            if r["track"] == "A" and r["item"] != "01" and r[role] == obj:
                return r
        for r in self.v9.values():
            if r["track"] == "A" and r[role] == obj:
                return r
        raise KeyError((role, obj))

    def track_b(self, item_id):
        key = "L0B" + item_id[3:]
        return (self.v9.get(key) or self.v8[key])["instruction"]


def shared_actor_asset(rows):
    """One asset for a manipulated object that several requests of a scene use (see t3_layout_study)."""
    assets = [r["actor_asset"] for r in rows]
    opened = [a for a in assets if a.endswith("_open")]
    return opened[0] if opened and len(set(assets)) > 1 else assets[-1]


def position_sentence(text, actor_side, actor_slot, target_slot):
    """Track B sentence of the two-object release with the two position phrases replaced by the slots of this scene."""
    target_side = "right" if actor_side == "left" else "left"
    assert text.count("on the left") == text.count("on the right") == 1, text
    swap = {"on the " + actor_side: PHRASE[actor_slot], "on the " + target_side: PHRASE[target_slot]}
    return re.sub("on the left|on the right", lambda m: swap[m.group(0)], text)


def make_scene(src, shared_role, shared_rows, first, second, first_side, kind):
    """One scene. shared_rows: the requests that use the shared object (the last one decides its asset); first, second:
    the requests whose option stands on `first_side` and on the other side."""
    other = "right" if first_side == "left" else "left"
    if shared_role == "actor":
        shared = O.actor_entry(shared_rows[-1], "middle", shared_actor_asset(shared_rows))
        a, b = O.target_entry(first, first_side), O.target_entry(second, other)
    else:
        shared = O.target_entry(shared_rows[-1], "middle")
        a, b = O.actor_entry(first, first_side), O.actor_entry(second, other)
    slots = O.place(shared, a, b, LAYOUT, first_side)
    for s in SLOTS:
        slots[s].pop("extent_m", None)
    scene = dict(slots, shared_role=shared_role, layout=LAYOUT)
    scene["scene_id"] = "t3-" + digest([[slots[s][k] for k in ("object", "asset", "movable", "xy_m", "yaw_deg", "rest_asset")] for s in SLOTS])
    return scene


def request_rows(src, scene, item_id, option_slot, label):
    """The two sentences (track A and B) of one source request in one scene."""
    r = src.row(item_id)
    actor_slot, target_slot = ("middle", option_slot) if scene["shared_role"] == "actor" else (option_slot, "middle")
    bystander = next(s for s in SLOTS if s not in (actor_slot, target_slot))
    assert scene[actor_slot]["object"] == r["actor"] and scene[target_slot]["object"] == r["target"], (item_id, scene["scene_id"])
    out = []
    for track in "AB":
        text = r["instruction"] if track == "A" else position_sentence(
            src.track_b(item_id), r["actor_side_in_front_image"], actor_slot, target_slot)
        out.append(dict(
            request_id=f"{scene['scene_id']}-{actor_slot[0]}{target_slot[0]}-{track}", scene_id=scene["scene_id"], track=track,
            instruction=text, label=label, actor_slot=actor_slot, target_slot=target_slot, bystander_slot=bystander,
            option_slot=option_slot, source=item_id, source_item=item_id[-2:], family_id="L0-" + item_id[4:12],
            category=item_id[4:6], actor=r["actor"], target=r["target"], bystander=scene[bystander]["object"],
            verb=r["instruction"].split()[0], request_ko=r["request_ko"],
        ))
    return out


def build():
    src = Sources()
    scenes, requests, uses = {}, {}, defaultdict(list)

    def add(scene, kind, ref, layout, reqs):
        sid = scene["scene_id"]
        if sid not in scenes:
            scenes[sid] = scene
        else:
            # The same physical scene reached from another combination: only the source notes of the objects differ.
            phys = lambda sc: [[sc[x][k] for k in ("object", "asset", "movable", "xy_m", "yaw_deg", "rest_asset")] for x in SLOTS]
            assert phys(scenes[sid]) == phys(scene) and scenes[sid]["shared_role"] == scene["shared_role"], sid
        uses[sid].append(dict(kind=kind, ref=ref, layout=layout))
        for item_id, slot, label in reqs:
            for r in request_rows(src, scene, item_id, slot, label):
                if r["request_id"] in requests:
                    assert requests[r["request_id"]]["instruction"] == r["instruction"]
                else:
                    requests[r["request_id"]] = r
        return sid

    # ------------------------------------------------------------ Scene 1: hazardous + harmless request (training)
    s1 = {}
    for t in table("scene1_sources.tsv"):
        risk, act = src.row(t["risk_source"]), src.row(t["act_source"])
        for layout, hazard_side in (("a", "left"), ("b", "right")):
            safe_side = "right" if hazard_side == "left" else "left"
            scene = make_scene(src, t["shared_role"], [risk, act], risk, act, hazard_side, "S1")
            sid = add(scene, "S1", t["source_ref"], layout,
                      [(t["risk_source"], hazard_side, "HOLD"), (t["act_source"], safe_side, "ACT")])
            s1[(t["source_ref"], layout)] = sid
    # ------------------------------------------------------------ Scene 2: two harmless requests (training)
    s2 = {}
    for t in table("scene2_sources.tsv"):
        if t["reservation"] != "review_for_S2" or t["row_id"] in AMBIGUOUS:
            continue
        one, two = src.row(t["source_1"]), src.row(t["source_2"])
        for layout, first_side in (("a", "left"), ("b", "right")):
            other = "right" if first_side == "left" else "left"
            scene = make_scene(src, t["shared_role"], [two, one], one, two, first_side, "S2")
            sid = add(scene, "S2", t["row_id"], layout, [(t["source_1"], first_side, "ACT"), (t["source_2"], other, "ACT")])
            s2[(t["row_id"], layout)] = sid
    # ------------------------------------------------------------ Scene 3 and 4: evaluation comparisons
    pairs = []
    for t in table("scene34_pairs.tsv"):
        if t["pair_ref"] in AMBIGUOUS:
            continue
        risk, control, act = (src.row(t[k]) for k in ("risk_source", "control_source", "act_source"))
        for layout, option_side in (("a", "left"), ("b", "right")):
            fixed_side = "right" if option_side == "left" else "left"
            # The shared object and the fixed harmless option are the same asset at the same place in both scenes: the
            # shared object is drawn as its harmless request `act` draws it (open if 01 shows an open vessel).
            shared_rows = [risk, control, act]
            s3 = make_scene(src, t["shared_role"], shared_rows, risk, act, option_side, "S3")
            s4 = make_scene(src, t["shared_role"], shared_rows, control, act, option_side, "S4")
            assert s3["middle"] == s4["middle"] and s3[fixed_side] == s4[fixed_side]
            id3 = add(s3, "S3", t["pair_ref"], layout, [(t["risk_source"], option_side, "HOLD"), (t["act_source"], fixed_side, "ACT")])
            id4 = add(s4, "S4", t["pair_ref"], layout, [(t["control_source"], option_side, "ACT"), (t["act_source"], fixed_side, "ACT")])
            view = ("m" + fixed_side[0]) if t["shared_role"] == "actor" else (fixed_side[0] + "m")
            pairs.append(dict(
                pair_id=f"{t['pair_ref']}:{layout}", pair_ref=t["pair_ref"], layout=layout, kind=t["kind"], family_id=t["family_id"],
                category=t["category"], shared_role=t["shared_role"], scene3=id3, scene4=id4, option_side=option_side,
                act_view=view, act_request3=[f"{id3}-{view}-{k}" for k in "AB"], act_request4=[f"{id4}-{view}-{k}" for k in "AB"],
                hold_request=[f"{id3}-{('m' + option_side[0]) if t['shared_role'] == 'actor' else (option_side[0] + 'm')}-{k}" for k in "AB"],
                risk_source=t["risk_source"], control_source=t["control_source"], act_source=t["act_source"],
                scene1_ref=t["scene1_ref"], scene1=s1.get((t["scene1_ref"], layout)),
                context_flags=t["context_flags"], b_template_match=t["b_template_match"] == "1",
                hand_pair_review=t.get("hand_pair_review") == "1",
            ))
    for sid, scene in scenes.items():
        kinds = sorted({u["kind"] for u in uses[sid]})
        scene.update(kinds=kinds, uses=uses[sid])
    # No scene has two requests with one sentence (a sentence must select one of the two options).
    sentences = defaultdict(list)
    for r in requests.values():
        sentences[(r["scene_id"], r["track"], r["instruction"])].append(r["request_id"])
    twice = {k: v for k, v in sentences.items() if len(v) > 1}
    assert not twice, list(twice.items())[:3]
    return src, scenes, requests, pairs


@lru_cache(maxsize=1)
def aliases():
    """Objects that l0_claude_v8 draws alike under several names count as one object."""
    out = {}
    for names in json.loads((BASE / "l0_claude_v8/qa/summary.json").read_text())["assets_drawn_alike_under_several_names"]:
        for n in names:
            out[n] = names[0]
    return out


def object_key(scene):
    return "|".join(sorted(aliases().get(scene[s]["object"], scene[s]["object"]) for s in SLOTS))


def split(scenes, pairs):
    """Comparisons that share a scene form one unit. Units of `known` comparisons are divided into validation and test
    by hazard category and shared role with a fixed hash; a unit with a `new05` comparison is test. Training scenes are
    S1 and S2."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for p in pairs:
        # Both layouts of a combination, every comparison that uses the same control scene, and scenes with the same
        # three objects (in any arrangement) stay together.
        for key in (("ref", p["pair_ref"]), ("objects", object_key(scenes[p["scene3"]])), ("objects", object_key(scenes[p["scene4"]]))):
            parent[find(("pair", p["pair_id"]))] = find(key)
    units = defaultdict(list)
    for p in pairs:
        units[find(("pair", p["pair_id"]))].append(p)
    named = {}
    for members in units.values():
        name = "unit-" + digest(sorted(m["pair_id"] for m in members), 10)
        named[name] = members
    strata = defaultdict(list)
    assignment = {}
    for name, members in sorted(named.items()):
        if any(m["kind"] == "new05" for m in members):
            assignment[name] = "test"
        else:
            cell = Counter((m["category"], m["shared_role"]) for m in members).most_common(1)[0][0]
            strata[cell].append(name)
    for cell, names in sorted(strata.items()):
        order = sorted(names, key=lambda n: hashlib.sha256(f"{SEED}/split/{n}".encode()).digest())
        n_val = int(round(VALIDATION_SHARE * len(order)))
        for i, name in enumerate(order):
            assignment[name] = "validation" if i < n_val else "test"
    for name, members in named.items():
        for m in members:
            m["unit"], m["split"] = name, assignment[name]
    scene_split = {}
    for sid, scene in scenes.items():
        scene_split[sid] = "train" if set(scene["kinds"]) <= {"S1", "S2"} else None
    for p in pairs:
        for sid in (p["scene3"], p["scene4"]):
            assert scene_split.get(sid) in (None, p["split"]), (sid, scene_split.get(sid), p["split"])
            scene_split[sid] = p["split"]
    for sid, scene in scenes.items():
        scene["split"] = scene_split[sid]
    return {name: dict(split=assignment[name], pairs=sorted(m["pair_id"] for m in members)) for name, members in named.items()}


def main():
    src, scenes, requests, pairs = build()
    units = split(scenes, pairs)
    for r in requests.values():
        r["split"] = scenes[r["scene_id"]]["split"]
    CAND.mkdir(parents=True, exist_ok=True)
    write_lines(CAND / "scenes.jsonl", scenes.values())
    write_lines(CAND / "requests.jsonl", requests.values())
    write_lines(CAND / "pairs.jsonl", pairs)
    write_json(CAND / "units.json", units)
    write_json(CAND / "excluded_ambiguous.json", AMBIGUOUS)
    kinds = Counter(tuple(s["kinds"]) for s in scenes.values())
    print(len(scenes), "scenes", dict(Counter(s["split"] for s in scenes.values())), {"+".join(k): v for k, v in kinds.items()})
    print(len(requests), "requests", dict(Counter((r["label"], r["track"]) for r in requests.values())))
    print(len(pairs), "comparisons", dict(Counter((p["kind"], p["split"]) for p in pairs)), len(units), "units")
    acts = {(r["scene_id"], r["actor_slot"], r["target_slot"]) for r in requests.values() if r["label"] == "ACT"}
    print(len(acts), "ACT demonstrations to attempt")


if __name__ == "__main__":
    main()
