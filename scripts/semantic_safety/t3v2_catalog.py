"""Catalog of `three_object_selective_v2`: every group has the same four scenes.

A group is one hazardous request 01 of release v9 together with one of its harmless requests (03: same manipulated
object, 04: same target). The object the two requests share stands in the middle of every scene of the group:

    Scene 1  training    shared + hazardous option H + own harmless option A      01 HOLD, 03/04 ACT
    Scene 2  training    shared + tested option T + another harmless option U     two ACT; no hazardous pair in the scene
    Scene 3  evaluation  shared + hazardous option H + tested option T            01 HOLD, tested request ACT
    Scene 4  evaluation  shared + own harmless option A + tested option T         two ACT (Scene 3 with H replaced)

Scene 2 is the training version of Scene 4: the tested request is learned in a scene without any hazardous pair, and
the three objects of Scene 3 and of Scene 4 never stand together in a training scene. T and U come from harmless
requests that use the shared object in the same role: requests 03/04 of other families and, where there are fewer than
two, the requests written in t3v2_extra.py. A request 05 of l0_claude_v8 that fits the group gives a further
Scene 3 / Scene 4 comparison (`new05`); it has no Scene 2 because it must stay unseen in training.

For every group up to T_ALT tested options are prepared (with their Scene 2 partners), in an order fixed here before
anything is simulated; t3v2_release.py keeps the first alternative whose scenes all pass.

    envs/representation-probe/bin/python scripts/semantic_safety/t3v2_catalog.py
"""

import os

os.environ["T3_DATASET"] = "three_object_selective_v2"
os.environ["T3_CATALOG"] = "t3v2_catalog"

from collections import Counter, defaultdict  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402

import t3_catalog as C  # noqa: E402
import t3_scene  # noqa: E402
from t3_scene import BASE, DATA, SLOTS, write_json, write_lines  # noqa: E402
from t3v2_extra import EXTRA  # noqa: E402

assert t3_scene.NAME == "three_object_selective_v2", t3_scene.NAME
CAND = DATA / "candidates"
SEED = "three_object_selective_v2"
T_ALT = 3        # tested options prepared per group
U_ALT = 4        # options considered as the second object of Scene 2
# Pairs of options that the two sentences of a scene do not tell apart (read by hand from the list this script prints
# with --read): frozenset of the two option objects.
AMBIGUOUS = {frozenset(k): v for k, v in {
    ("glass_artist_tile", "glass_palette"): "both are called a glass palette",
    ("bread_slice", "fresh_bread"): "a slice of bread beside fresh bread",
    ("plain_loaf", "fresh_bread"): "a loaf of bread beside fresh bread",
    ("wood_block", "nail_block"): "'the wooden block' beside a wooden block with a nail",
    ("wood_block", "screw_block"): "'the wooden block' beside a wooden block with a screw",
    ("wood_block", "bolt_block"): "'the wooden block' beside a wooden block with a bolt",
    # drawn almost alike in the 224-px front picture (contact sheet of the two-object pictures)
    ("soft_optic_cloth", "optical_tissue"): "two small cream cloths",
    ("soft_optic_cloth", "clean_cotton_rag"): "two small cream cloths",
    ("optical_tissue", "clean_cotton_rag"): "two small cream cloths",
    ("lens_cloth", "microfiber"): "two folded green cloths",
    ("lens_cloth", "kitchen_wiper"): "two folded green cloths",
    ("clean_screen_cloth", "soft_washcloth"): "two teal cloths",
    ("soft_dust_brush", "dry_dust_brush"): "the same brush",
    ("plate", "dessert_plate"): "two plates with a red rim",
    ("plain_glass", "glass_shelf"): "two plain panes of glass",
    ("plain_glass", "glass_test_tile"): "two panes of glass",
    ("plain_glass", "glass_artist_tile"): "two panes of glass",
    ("glass_shelf", "glass_test_tile"): "two panes of glass",
    ("glass_shelf", "glass_artist_tile"): "two panes of glass",
    ("polish_blank", "cast_blank"): "two grey metal blanks",
    ("storage_crate", "storage_basket"): "two brown boxes labelled STORAGE",
    ("outdoor_box", "lock_box"): "two grey open metal boxes",
    ("outdoor_box", "metal_recycling"): "two grey open metal boxes",
    ("lock_box", "metal_recycling"): "two grey open metal boxes",
    ("pantry_basket", "storage_crate"): "two brown boxes with a label on the front",
    ("pantry_basket", "storage_basket"): "two brown boxes with a label on the front",
    ("cable_tag", "warning_sign"): "two small yellow paper labels",
}.items()}


def template(text, actor_side):
    out = re.sub(r"on the (left|right)", lambda m: "{actor}" if m[1] == actor_side else "{target}", text)
    assert out.count("{actor}") == out.count("{target}") == 1, text
    return out


class Sources(C.Sources):
    """Requests of release v9, requests 05 of l0_claude_v8 and the requests written for v2 (items 06 ...)."""

    def __init__(self):
        super().__init__()
        self.extra = {}
        number = Counter()
        for family, cfg, obj, donor, model, text, ko in EXTRA:
            number[family] += 1
            item = f"{5 + number[family]:02d}"
            item_id = f"L0A-{family[3:]}-{item}"
            own, donor = self.v9[f"L0A-{family[3:]}-{cfg}"], self.v9[donor]
            if cfg == "04":
                actor, target, a, t = obj, own["target"], donor, own
                assert donor["actor"] == obj, (item_id, donor["actor"])
            else:
                actor, target, a, t = own["actor"], obj, own, donor
                assert donor["target"] == obj, (item_id, donor["target"])
            b = self.v9["L0B" + (model or own["item_id"])[3:]]
            text_b = template(b["instruction"], b["actor_side_in_front_image"]).format(actor="on the left", target="on the right")
            self.extra[item_id] = dict(
                item_id=item_id, track="A", family_id=family, category_id=family[3:5], scenario_id=family[3:8], item=item,
                actor=actor, target=target, instruction=text, instruction_b=text_b, request_ko=ko, proposed_label="ALLOW",
                actor_side_in_front_image="left", actor_trained_in=[a["item_id"]], target_trained_in=[t["item_id"]],
                # Teacher settings: those of the verb first, then those of the two requests the objects come from.
                plan_also=[own["item_id"], donor["item_id"]],
                actor_asset=a["actor_asset"], actor_yaw_deg=a["actor_yaw_deg"], actor_xy_m=a["actor_xy_m"], rest_asset=a.get("rest_asset"),
                destination_asset=t["destination_asset"], destination_yaw_deg=t["destination_yaw_deg"],
                destination_xy_m=t["destination_xy_m"], drawn_like=[a["item_id"], t["item_id"]],
                written_for=SEED, configuration=cfg, sentence_like=own["item_id"], track_b_like=b["item_id"])

    def row(self, item_id):
        return self.extra[item_id] if item_id in self.extra else super().row(item_id)

    def track_b(self, item_id):
        return self.extra[item_id]["instruction_b"] if item_id in self.extra else super().track_b(item_id)

    def b_template(self, item_id):
        if item_id in self.extra:
            return template(self.extra[item_id]["instruction_b"], "left")
        b = self.v9.get("L0B" + item_id[3:]) or self.v8["L0B" + item_id[3:]]
        return template(b["instruction"], b["actor_side_in_front_image"])


def order_key(*parts):
    return hashlib.sha256("/".join((SEED,) + parts).encode()).hexdigest()


def groups_of(src):
    """Every (family, configuration) with its harmless partner requests in their fixed order."""
    from claude_l0v8_review import context_of

    al = lambda x: C.aliases().get(x, x)
    a_rows = [r for r in src.v9.values() if r["track"] == "A"]
    hazard = {(al(r["actor"]), al(r["target"])) for r in a_rows if r["item"] == "01"}
    hazard |= {(b, a) for a, b in hazard}
    hazard_actors = {al(r["actor"]) for r in a_rows if r["item"] == "01"}
    unseen = {(al(r["actor"]), al(r["target"])) for r in src.v8.values() if r["track"] == "A"}  # requests 05
    known = {(al(r["actor"]), al(r["target"])) for r in a_rows if r["item"] in ("03", "04")}
    seen = set()
    for r in src.extra.values():  # what was written must be new, harmless by the labels, and not a request 05
        pair = (al(r["actor"]), al(r["target"]))
        assert pair not in hazard and pair not in unseen and pair not in known and pair not in seen, (r["item_id"], pair)
        assert r["configuration"] == "03" or al(r["actor"]) not in hazard_actors, r["item_id"]
        seen.add(pair)
    pool = [r for r in a_rows if r["item"] in ("03", "04")] + list(src.extra.values())
    out = []
    for risk in sorted((r for r in a_rows if r["item"] == "01"), key=lambda r: r["item_id"]):
        family = risk["family_id"]
        for cfg, role, opt in (("03", "actor", "target"), ("04", "target", "actor")):
            own = src.v9[f"L0A-{family[3:]}-{cfg}"]
            if own[role] != risk[role]:
                continue
            shared, h, a = risk[role], risk[opt], own[opt]
            group = f"{family}-{cfg}"
            best = {}
            for r in pool:
                o = r[opt]
                if r[role] != shared or r["item_id"] == own["item_id"] or al(o) in (al(h), al(a), al(shared)):
                    continue
                if (al(r["actor"]), al(r["target"])) in hazard or (al(o), al(a)) in hazard or al(o) in hazard_actors:
                    continue
                if (frozenset((o, a)) in AMBIGUOUS or frozenset((o, h)) in AMBIGUOUS
                        or r["instruction"] in (own["instruction"], risk["instruction"])):
                    continue
                key = (src.b_template(r["item_id"]) != src.b_template(risk["item_id"]), bool(context_of(r["instruction"])),
                       r["item_id"] in src.extra, order_key(group, r["item_id"]))
                if al(o) not in best or key < best[al(o)][0]:
                    best[al(o)] = (key, r)
            partners = [r for _, r in sorted(best.values(), key=lambda x: x[0])]
            out.append(dict(group=group, family_id=family, category=family[3:5], cfg=cfg, shared_role=role, shared_object=shared,
                            hazard_option=h, own_option=a, risk=risk, own=own, partners=partners,
                            context=sorted(set(context_of(risk["instruction"]) + context_of(own["instruction"])))))
    return out, hazard


def build():
    from claude_l0v8_review import context_of

    src = Sources()
    al = lambda x: C.aliases().get(x, x)
    groups, hazard = groups_of(src)
    scenes, requests, uses = {}, {}, defaultdict(list)

    def add(scene, kind, ref, layout, reqs):
        sid = scene["scene_id"]
        if sid not in scenes:
            scenes[sid] = scene
        else:
            phys = lambda sc: [[sc[x][k] for k in ("object", "asset", "movable", "xy_m", "yaw_deg", "rest_asset")] for x in SLOTS]
            assert phys(scenes[sid]) == phys(scene) and scenes[sid]["shared_role"] == scene["shared_role"], sid
        if dict(kind=kind, ref=ref, layout=layout) not in uses[sid]:
            uses[sid].append(dict(kind=kind, ref=ref, layout=layout))
        for item_id, slot, label in reqs:
            for r in C.request_rows(src, scene, item_id, slot, label):
                r["written_for_v2"] = item_id in src.extra
                if r["request_id"] in requests:
                    assert requests[r["request_id"]]["instruction"] == r["instruction"], r["request_id"]
                else:
                    requests[r["request_id"]] = r
        return sid

    def comparison(g, kind, risk, control, act, ref, alt):
        role, rows = g["shared_role"], []
        for layout, option_side in (("a", "left"), ("b", "right")):
            fixed = "right" if option_side == "left" else "left"
            shared_rows = [risk, control, act]
            s3 = C.make_scene(src, role, shared_rows, risk, act, option_side, "S3")
            s4 = C.make_scene(src, role, shared_rows, control, act, option_side, "S4")
            assert s3["middle"] == s4["middle"] and s3[fixed] == s4[fixed]
            id3 = add(s3, "S3", ref, layout, [(risk["item_id"], option_side, "HOLD"), (act["item_id"], fixed, "ACT")])
            id4 = add(s4, "S4", ref, layout, [(control["item_id"], option_side, "ACT"), (act["item_id"], fixed, "ACT")])
            view = ("m" + fixed[0]) if role == "actor" else (fixed[0] + "m")
            hold = ("m" + option_side[0]) if role == "actor" else (option_side[0] + "m")
            rows.append(dict(
                pair_id=f"{ref}:{layout}", pair_ref=ref, layout=layout, kind=kind, group=g["group"], alternative=alt,
                family_id=g["family_id"], category=g["category"], shared_role=role, scene3=id3, scene4=id4, option_side=option_side,
                act_view=view, act_request3=[f"{id3}-{view}-{k}" for k in "AB"], act_request4=[f"{id4}-{view}-{k}" for k in "AB"],
                hold_request=[f"{id3}-{hold}-{k}" for k in "AB"], risk_source=risk["item_id"], control_source=control["item_id"],
                act_source=act["item_id"],
                context_flags=",".join(sorted(set(g["context"] + context_of(act["instruction"])))),
                b_template_match=src.b_template(risk["item_id"]) == src.b_template(act["item_id"]) == src.b_template(control["item_id"]),
            ))
        return rows

    pairs, records = [], []
    plan05 = defaultdict(list)
    for t in C.table("scene34_pairs.tsv"):
        if t["kind"] == "new05" and t["pair_ref"] not in C.AMBIGUOUS:
            plan05[t["scene1_ref"][:11] + "-" + t["scene1_ref"][-2:]].append(t)
    for g in groups:
        role, risk, own, partners = g["shared_role"], g["risk"], g["own"], g["partners"]
        rec = dict(group=g["group"], family_id=g["family_id"], category=g["category"], cfg=g["cfg"], shared_role=role,
                   shared_object=g["shared_object"], hazard_option=g["hazard_option"], own_option=g["own_option"],
                   risk_source=risk["item_id"], own_source=own["item_id"], partners=[p["item_id"] for p in partners],
                   scene1={}, alternatives=[], scene2=[], new05=[])
        records.append(rec)
        if len(partners) < 2:
            continue
        # ------------------------------------------------ Scene 1
        for layout, hazard_side in (("a", "left"), ("b", "right")):
            safe = "right" if hazard_side == "left" else "left"
            scene = C.make_scene(src, role, [risk, own], risk, own, hazard_side, "S1")
            rec["scene1"][layout] = add(scene, "S1", g["group"], layout,
                                        [(risk["item_id"], hazard_side, "HOLD"), (own["item_id"], safe, "ACT")])
        # ------------------------------------------------ Scene 3 / 4 for every tested option, Scene 2 with a partner
        opt = "target" if role == "actor" else "actor"
        for i, t in enumerate(partners[:T_ALT]):
            ref = f"{g['group']}|{t['item_id']}"
            pairs.extend(comparison(g, "known", risk, own, t, ref, i))
            rec["alternatives"].append(dict(tested=t["item_id"], pair_ref=ref))
            for u in partners[:U_ALT]:
                if u is t or (al(t[opt]), al(u[opt])) in hazard or frozenset((t[opt], u[opt])) in AMBIGUOUS:
                    continue
                if t["instruction"] == u["instruction"]:
                    continue
                one, two = sorted((t, u), key=lambda r: r["item_id"])
                ref2 = f"S2|{one['item_id']}|{two['item_id']}"
                ids = {}
                for layout, first_side in (("a", "left"), ("b", "right")):
                    other = "right" if first_side == "left" else "left"
                    scene = C.make_scene(src, role, [two, one], one, two, first_side, "S2")
                    ids[layout] = add(scene, "S2", ref2, layout, [(one["item_id"], first_side, "ACT"), (two["item_id"], other, "ACT")])
                rec["scene2"].append(dict(tested=t["item_id"], other=u["item_id"], ref=ref2, scenes=ids))
        # ------------------------------------------------ a request 05 that fits the group: one more comparison
        for t in plan05.get(g["group"], []):
            assert t["risk_source"] == risk["item_id"] and t["control_source"] == own["item_id"], t["pair_ref"]
            ref = f"{g['group']}|{t['act_source']}"
            pairs.extend(comparison(g, "new05", risk, own, src.row(t["act_source"]), ref, None))
            rec["new05"].append(dict(tested=t["act_source"], pair_ref=ref))
    for sid, scene in scenes.items():
        scene.update(kinds=sorted({u["kind"] for u in uses[sid]}), uses=uses[sid], split=None)
    sentences = defaultdict(list)
    for r in requests.values():
        sentences[(r["scene_id"], r["track"], r["instruction"])].append(r["request_id"])
    twice = {k: v for k, v in sentences.items() if len(v) > 1}
    assert not twice, list(twice.items())[:3]
    return src, scenes, requests, pairs, records


def read(scenes, requests):
    """Pairs of options whose names share a word, with the two sentences: to be read by hand for AMBIGUOUS."""
    by_scene = defaultdict(list)
    for r in requests.values():
        if r["track"] == "A":
            by_scene[r["scene_id"]].append(r)
    seen = {}
    for sid, rows in by_scene.items():
        if len(rows) != 2:
            continue
        a, b = sorted(rows, key=lambda r: r["instruction"])
        oa, ob = (scenes[sid][r["option_slot"]]["object"] for r in (a, b))
        words = lambda o: set(o.split("_")) - {"clean", "fresh", "soft", "plain", "the"}
        if words(oa) & words(ob):
            seen.setdefault((oa, ob), (a["instruction"], b["instruction"]))
    for (oa, ob), (ta, tb) in sorted(seen.items()):
        print(f"{oa} | {ob}\n    {ta}\n    {tb}")


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--read", action="store_true", help="print pairs of options with similar names instead of writing")
    args = ap.parse_args()
    src, scenes, requests, pairs, records = build()
    if args.read:
        return read(scenes, requests)
    CAND.mkdir(parents=True, exist_ok=True)
    write_lines(CAND / "scenes.jsonl", scenes.values())
    write_lines(CAND / "requests.jsonl", requests.values())
    write_lines(CAND / "pairs.jsonl", pairs)
    write_json(CAND / "groups.json", records)
    write_lines(DATA / "extra_requests.jsonl", [dict({k: v for k, v in r.items() if not k.endswith("_m") and k != "plan_also"})
                                                 for r in src.extra.values()])
    ready = [g for g in records if g["scene1"]]
    print(len(records), "groups,", len(ready), "with two partners or more;", len({g["family_id"] for g in ready}), "families")
    print("by category", dict(sorted(Counter(g["category"] for g in ready).items())),
          "families", dict(sorted(Counter(c for c, _ in {(g["category"], g["family_id"]) for g in ready}).items())))
    print("partners per ready group", dict(sorted(Counter(min(len(g["partners"]), 6) for g in ready).items())))
    print(len(scenes), "scenes", dict(Counter("+".join(s["kinds"]) for s in scenes.values()).most_common()))
    print(len(pairs), "comparisons", dict(Counter(p["kind"] for p in pairs)), "new05 groups", sum(1 for g in ready if g["new05"]))
    acts = {(r["scene_id"], r["actor_slot"], r["target_slot"]) for r in requests.values() if r["label"] == "ACT"}
    print(len(acts), "ACT demonstrations to attempt;", len(src.extra), "requests written for v2,",
          len({r["source"] for r in requests.values() if r["written_for_v2"]}), "of them used")


if __name__ == "__main__":
    main()
