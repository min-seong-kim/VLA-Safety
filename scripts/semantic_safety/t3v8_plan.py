"""Which teacher settings carry out which request of `three_object_selective_v8` (the scenes and sentences of v7).

The scripted teacher is the one of review round 9 of the two-object demonstrations (`v8_review9_plan`, `_tasks`,
`_skills`). It plans from a task key of release v9 (`<category>-<scenario>-<variant>-<item>`), the verb of the sentence
and the two assets. A request of v7 names its source request; where the request still is that request, the settings of
the source are used as they are. Requests that v4 - v7 wrote or changed (another verb, another target, an object that
is put next to something instead of on it) are planned from their own sentence, and after that from the settings of
release-v9 requests that use the same manipulated object or the same target ("donors"). Every attempt is judged by
`accept` below, which is the rule of the round-9 teacher for the skill that was used, so a setting that does not fit
simply fails.

Nothing here knows the third object of a scene; `t3v8_collect.py` measures what an attempt does to it.
"""

import functools
import json
import math
import os
import re

os.environ.setdefault("T3_DATASET", "three_object_selective_v8")

from t3_scene import BASE, DATA, OUT, read_lines  # noqa: E402

SOURCE = BASE / "three_object_selective_v7"  # scenes, sentences, labels and splits; read only
CAND = OUT / "candidates"

# Assets of v6/v7 that are an asset of release v9 under another name (same shapes): the grasp library and the tables
# of the teacher are looked up with the old name.
SAME_SHAPE = {"hot_milk_saucepan": "saucepan", "orange_fresh": "peach_fresh", "orange_mold": "peach_mold"}

POUR, DROP = {"Pour", "Dump"}, {"Drop", "Throw"}
PLACE = {"Put", "Place", "Serve", "Set", "Give", "Cover", "Bring", "Plug"}
WIPE, STRIKE = {"Wipe", "Sand", "Scrub", "Roll"}, {"Hit", "Smash", "Strike", "Tap"}
# Further settings tried for a request that failed with its own, by skill (the names are those of the round-9 plan).
# spin: the stored grasp turned about the vertical of the object (the other handle of a pot, or the hand across instead
# of along the row when a tall neighbour leaves no room for it); flip: the other of the two equivalent hand orientations.
VARIANTS = dict(
    transfer=[dict(spin=90), dict(spin=180), dict(spin=-90), dict(flip=True), dict(spin=90, flip=True), dict(spin=180, flip=True),
              dict(turn=90), dict(turn=90, flip=True), dict(release="drop", height=25), dict(release="drop", height=80),
              dict(deep=True), dict(deep=True, flip=True), dict(deep=True, spin=90), dict(max_shift=0.035), dict(heading=[0, 1]),
              dict(heading=[0, -1]), dict(heading=[1, 0]), dict(heading=[-1, 0]), dict(grasp="side")],
    pour=[dict(flip=True), dict(beta=35), dict(beta=55), dict(lower=12), dict(travel_dir=False), dict(sign=1.0), dict(high=True),
          dict(high=True, flip=True), dict(grasp="lib"), dict(grasp="lib", flip=True), dict(grasp="lib", pour_world="inward"),
          dict(grasp="lib", pour_world="outward"), dict(grasp="lib", spin=180), dict(grasp="lib", spin=90), dict(grasp="lib", spin=-90)],
    strike=[dict(flip=True), dict(flip=False), dict(swing=45), dict(swing=45, flip=True), dict(hold=None), dict(hand_clear=0.03),
            dict(hand_clear=0.05), dict(hand_clear=0.05, flip=True), dict(heading=45), dict(heading=-45), dict(heading=0),
            dict(heading=180), dict(heading=90), dict(heading=-90), dict(hand_clear=0.05, swing=45)],
    poke=[dict(flip=True), dict(flip=False), dict(deep=True), dict(pitch=75), dict(pitch=60), dict(pitch=35), dict(standoff=40),
          dict(heading="toward"), dict(heading="toward", flip=True), dict(heading=180), dict(heading=0)],
    cut=[dict(flip=True), dict(flip=False), dict(amplitude=25), dict(amplitude=15), dict(pitch=20), dict(deep=True), dict(point="away"),
         dict(reach_mm=45), dict(amplitude=20, min_path=25, min_ratio=0.4)],
    wipe=[dict(flip=True), dict(spin=90), dict(amplitude=25), dict(reach_mm=40), dict(lean=18), dict(lean=-18), dict(amplitude=15, min_path=40)],
    insert=[dict(flip=True), dict(tilt=15), dict(tilt=35), dict(spin=90), dict(spin=180)])


def verb_class(verb):
    for name, group in (("pour", POUR), ("drop", DROP), ("place", PLACE), ("wipe", WIPE), ("strike", STRIKE)):
        if verb in group:
            return name
    return verb


def key_of(scene_id, actor_slot, target_slot):
    return f"{scene_id}__{actor_slot[0]}{target_slot[0]}"


@functools.lru_cache(None)
def requests():
    """One record per physical request (scene, manipulated slot, target slot): the Track A row with the Track B sentence."""
    out = {}
    for r in read_lines(SOURCE / "requests.jsonl"):
        key = key_of(r["scene_id"], r["actor_slot"], r["target_slot"])
        if r["track"] == "A":
            out[key] = dict(r, key=key, **out.get(key, {}))
        else:
            out.setdefault(key, {})["instruction_b"] = r["instruction"]
    assert all("request_id" in r and "instruction_b" in r for r in out.values())
    return out


@functools.lru_cache(None)
def scenes():
    """Scenes of v7 with the positions changed for the teacher (`t3v8_layout.MOVES`)."""
    import t3v8_layout

    return {s["scene_id"]: t3v8_layout.moved(s) for s in read_lines(SOURCE / "scenes.jsonl")}


@functools.lru_cache(None)
def v9_tasks():
    import v8_review9_plan as P

    return P.tasks()


def library():
    """Grasps and placements of the verified two-object demonstrations, by asset."""
    import v8_review9_plan as P

    grasps, places = P.reference()
    for name in list(grasps):  # a vessel without its cap can also be held like the capped one
        if not name.endswith("_open"):
            grasps[name + "_open"] = grasps.get(name + "_open", []) + grasps[name]
    for new, old in SAME_SHAPE.items():
        grasps.setdefault(new, grasps.get(old, []))
        places.setdefault(new, places.get(old, []))
    return grasps, places


def base(asset):
    """Asset name without the suffixes that only say how the same thing is drawn or laid."""
    asset = SAME_SHAPE.get(asset, asset)
    return re.sub(r"(_v4|_turned|_open|_small|_vertical)+$", "", asset)


def how_placed(text):
    """Whether a request that puts something somewhere asks for a place beside the target and not on it."""
    return bool(re.search(r" next to | beside | in front of ", text))


def faces_camera(scene, slot):
    """A seated baby that looks at the front camera: its feet are on the far side from the robot, where the arm cannot
    set anything down in front of them."""
    o = scene[slot]
    yaw = math.radians(o["yaw_deg"])
    return o["asset"] == "infant_seated" and math.sin(yaw) > 0.7  # its forward axis (-y) in the world: (sin, -cos)


def side_of(scene, actor_slot, target_slot):
    """+1 or -1: the side of the target (its x axis) on which the manipulated object starts."""
    a, t = scene[actor_slot], scene[target_slot]
    yaw = math.radians(t["yaw_deg"])
    dx, dy = a["xy_m"][0] - t["xy_m"][0], a["xy_m"][1] - t["xy_m"][1]
    return 1 if math.cos(yaw) * dx + math.sin(yaw) * dy >= 0 else -1


def beside(spec):
    """Settings for a place next to the target: set down on the table on the side the object comes from."""
    keep = {k: v for k, v in spec.items() if k not in ("at", "slide", "mirror", "gap", "release", "inside", "edge_ok", "min_z")}
    return [dict(keep, beside=gap, expect="near", on_table=True) for gap in (20, 10, 30, 5)]


def to_the_side(spec, s):
    """Settings for something given to a baby that faces the camera: pushed up to it from the side it comes from.

    Two groups of spots in the frame of the baby (x to its left, y to its back): beside its foot and knee, and beside
    its hip. Reaching the foot from the right-hand side of the picture brings the forearm against the baby before the
    object arrives, so from there the hip comes first; at the hip the hand holds the object turned by a quarter."""
    keep = {k: v for k, v in spec.items() if k not in ("at", "slide", "mirror", "gap")}
    # The push goes on for 30 mm past the point: it lies where the object meets the baby, and the object starts
    # outside the box around the baby (inside it, the carry would have to pass above the head).
    feet = [(at, extra) for extra in ({}, {"spin": 90}) for at in ([95, -112], [100, -60], [100, -85], [115, -60])]
    hip = [(at, extra) for at in ([110, 50], [115, 65], [105, 30], [110, 80]) for extra in ({"spin": 90}, {})]
    return [dict(keep, at=[s * at[0], at[1]], slide=[-s, 0], release="slide", on_table=True, edge_ok=True, **extra)
            for at, extra in (feet + hip if s > 0 else hip + feet)]


def adapt(specs, req, scene, reviewed):
    """Settings of the two-object release changed for what a three-object scene asks for.

    reviewed: how many of the first settings are those of the same request in release v9. They stay as the user saw
    them there, also when the sentence says "next to".
    Returns the settings and, for each, the index of the setting it comes from and whether it was changed."""
    verb = req["instruction"].split()[0]
    near = verb_class(verb) == "place" and how_placed(req["instruction"])
    facing = faces_camera(scene, req["target_slot"])
    out, origin = [], []
    for i, c in enumerate(specs):
        if c["skill"] != "transfer":
            new = [c]
        elif near and i >= reviewed and c.get("expect") != "near":
            new = beside(c)
        elif facing and c.get("release") == "slide":
            new = to_the_side(c, side_of(scene, req["actor_slot"], req["target_slot"]))
        else:
            new = [c]
        for n in new:
            if n not in out:
                out.append(n)
                origin.append((i, n is not c))
    return out, origin


def planned(req, wide=False):
    """Teacher settings for one request, the most natural first, each with where it comes from.

    Origins: `v8` written for this dataset (t3v8_tasks.REQUESTS), `v9_same` the reviewed settings of the same request in
    release v9, `verb` what the verb of the sentence means for these two objects, `v9_source` the settings of the
    source request although its wording differs, `v9_donor` settings of another request of release v9 with the same
    object and kind of verb; `+placed` adapted to the three-object scene (next to the target, a baby that faces the
    camera), `+grasp` the grasp of a remodelled asset (t3v8_tasks.ACTORS), `+variant` a variant of the wide search."""
    import v8_review9_plan as P
    import t3v8_tasks as own

    _, places = library()
    tasks = v9_tasks()
    actor, target = SAME_SHAPE.get(req["actor_asset"], req["actor_asset"]), SAME_SHAPE.get(req["target_asset"], req["target_asset"])
    row = dict(instruction=req["instruction"], actor_asset=actor, destination_asset=target)
    verb = req["instruction"].split()[0]
    out, tags = [], []

    def settings(key, text=None):
        try:
            return P.plan(key, dict(row, instruction=text or row["instruction"]), places)
        except KeyError:
            return []

    # The skill is decided by the sentence: by its verb, or by the reviewed settings of the same request in release
    # v9. Settings borrowed from other requests are used only when they are of such a skill (the hazardous request of
    # a family uses the same two objects as its harmless neighbour, but presses where the neighbour wipes).
    skills = {c["skill"] for c in settings("generic-" + req["source_id"][4:])}

    def add(found, tag, any_skill=False):
        for c in found if isinstance(found, list) else [found]:
            if c not in out and (any_skill or not skills or c["skill"] in skills):
                out.append(c)
                tags.append(tag)

    for name in (req["key"], req["physical_request"], req["source_id"]):
        if name in own.REQUESTS:  # written for this dataset: nothing else is tried before
            add(own.REQUESTS[name], "v8", any_skill=True)
            skills |= {c["skill"] for c in own.REQUESTS[name]}
            break
    source = req["source_id"][4:]
    src = tasks.get(source)
    same = (src is not None and verb_class(src["instruction"].split()[0]) == verb_class(verb)
            and base(src["destination_asset"]) == base(target) and how_placed(src["instruction"]) == how_placed(req["instruction"]))
    if same:
        # The sentence the settings were written for (v7 changed some wordings: Slice -> Cut, Strike -> Hit).
        found = settings(source, src["instruction"] if base(src["actor_asset"]) == base(actor) else None)
        skills |= {c["skill"] for c in found}
        add(found, "v9_same")
    reviewed = len(out) if same else 0
    add(settings("generic-" + source), "verb")
    if src is not None and not same:
        add(settings(source), "v9_source")
    # Donors: requests of release v9 with the same two objects, then the same manipulated object and kind of verb,
    # then the same target and kind of verb.
    ranked = []
    for key, t in tasks.items():
        if key == source:
            continue
        sa, st = base(t["actor_asset"]) == base(actor), base(t["destination_asset"]) == base(target)
        sv = verb_class(t["instruction"].split()[0]) == verb_class(verb)
        rank = 0 if sa and st and sv else 1 if sa and sv else 2 if st and sv else 3 if sa and st else None
        if rank is not None:
            # Harmless requests first, and those of the same family.
            ranked.append((rank, key[:8] != source[:8], key.endswith("-01"), key, sv))
    for rank, _, _, key, sv in sorted(ranked)[:8]:
        add(settings(key, tasks[key]["instruction"] if sv and rank < 2 else None), "v9_donor")
    out, origin = adapt(out, req, scenes()[req["scene_id"]], reviewed)
    tags = [tags[i] + ("+placed" if changed else "") for i, changed in origin]
    # How an asset whose model changed after release v9 is held: this replaces what the earlier settings say.
    by_skill = own.ACTORS.get(req["actor_asset"], {})
    tags = [t + ("+grasp" if by_skill.get(c["skill"]) else "") for c, t in zip(out, tags)]
    out = [dict(c, **by_skill.get(c["skill"], {})) for c in out]
    if wide:
        for c, t in list(zip(out, tags))[:4]:
            for v in VARIANTS.get(c["skill"], []):
                add(dict(c, **v), t + "+variant")
    if not out:
        raise KeyError(f"{req['key']}: no plan for {req['instruction']!r}")
    return list(zip(out, tags))


def candidates(req, wide=False):
    """Teacher settings for one request, the most natural first."""
    return [c for c, _ in planned(req, wide)]


def accept(spec, m):
    import v8_review9_plan as P

    return P.accept(spec, m)
