"""Layouts and teacher settings of `three_object_selective_v11`.

Training scenes (Scene 1 and Scene 2 of a family) exist in LAYOUTS layouts, and every harmless request of a training
scene is carried out once in each of them:

    a      the layout of the catalog
    j<n>   every object moved by up to XY_MM and turned by up to YAW_DEG
    x<n>   the two options exchanged around the shared object, then moved in the same way

A scene with an appliance has no exchanged layouts (the microwave and the oven stand at one end of the row in every
scene); it has four moved ones. Evaluation scenes (Scene 3 and Scene 4) have their catalog layout only.

When the teacher fails in a layout, another one is drawn for the same code (`attempt`); from the third on the two
options also stand WIDER_MM further out, and from the fifth twice that (the arm needs room beside a tall object).

Settings. A request of v11 is planned like the request of v10 it comes from (`t3v10_plan.planned`, in the scene of
v11), preceded by the settings v10 released for the same two models. Then:

    - the motion is made once (`convert`): one blow, one pull of the blade or the pad, one press that is held; an
      appliance is not closed;
    - an object is held in one way in every request (`GRASP`).

A layout that is identified by `<scene>-<code>`; its requests by `<scene>-<code>__<actor slot><target slot>`.
"""

import copy
import functools
import hashlib
import json
import os

NAME = "three_object_selective_v11"
os.environ["T3_DATASET"] = NAME

import numpy as np  # noqa: E402

import t3_scene  # noqa: E402
from t3_scene import BASE, DATA, OUT, read_lines  # noqa: E402

assert t3_scene.NAME == NAME, "t3_scene was imported for another dataset before this module"
t3_scene.ASSETS = DATA  # `t3_scene.py` is frozen by the pilot protocol, so the models of v11 are named here

import t3v8_plan as p8  # noqa: E402
import t3v9_plan as p9  # noqa: E402
import t3v10_plan as p10  # noqa: E402
import t3v11_catalog as catalog  # noqa: E402
import t3v11_objects as O  # noqa: E402
from t3v8_plan import key_of  # noqa: E402

V10 = BASE / "three_object_selective_v10"
CAND = OUT / "candidates"
SCENES = OUT / "scenes"
SLOTS = ("left", "middle", "right")
LAYOUTS = 5
CODES = dict(row=("a", "x1", "j1", "x2", "j2"), fixed=("a", "j1", "j2", "j3", "j4"))  # further j<n> fill in for a layout that fails
XY_MM = 15.0
YAW_DEG = dict(movable=10.0, fixed=5.0)
ATTEMPTS = 6        # layouts drawn for one code; the last three with half the amplitude
MIN_GAP_MM = 30.0   # smallest distance between two neighbouring objects of a layout
WIDER_MM = 25.0     # the options of a row stand this much further out in every second layout drawn after a failure
MAX_Y = 0.33        # ... but not further out than this
SEED = "t3v11"
REACH_YAW = catalog.REACHING

# New models have the shape of a model the planners know.
p8.SAME_SHAPE["toilet_sponge"] = "soft_sponge"

# One way to hold an object, in every request. Vessels are taken at their body from the side (as every pour of v10
# does), also when they are only handed over or put away; tools at the handle the motion needs.
_SIDE = ("hcl_bottle_open", "dish_detergent_open", "water_glass", "coffee_mug", "milk_jug", "sesame_shaker", "chipped_glass")
GRASP = {
    "kitchen_knife_v4": dict(hold="handle", site_z=26),
    "hammer": dict(hold="handle"),
    "screwdriver": dict(deep=True, shift=[0, -45, 0]),
    "bleach_bottle_open": dict(grasp="side", grip_height=90),
    "weed_killer_open": dict(grasp="side", grip_height=90),
    "water_bottle_open": dict(grasp="side", grip_height=94),
    **{name: dict(grasp="side") for name in _SIDE},
}
STROKE = ("amplitude", "cycles", "draw", "stroke", "point", "min_path", "min_ratio", "stroke_speed")
THRUST = ("thrusts", "twist", "twist_cycles", "nod", "nod_touch", "nod_hold", "nod_speed", "pull", "pull_back", "release", "steady", "hold")
SKILL_OF = dict(place="transfer", insert="insert", pour="pour", light="pour", cut="cut", wipe="wipe", hit="strike", press="poke")
PULL_MM = dict(cut=50, wipe=40)
# Metres per control tick of the one stroke. The strokes of v10 run at 5 mm per tick: 40 mm are over in 0.4 s, and on
# an uneven surface (a hand) the pad loses the surface. A slower stroke stays on it and can be seen.
STROKE_SPEED = dict(cut=0.0025, wipe=0.002)
PRESS_TICKS = 20


# ------------------------------------------------------------------------------------------------- catalog, layouts
LAYOUT = DATA / "layout"


@functools.lru_cache(None)
def models():
    return json.loads((DATA / "assets/manifest.json").read_text())


def signature(scene):
    """What a stored layout was made for: the objects of the catalog scene (models included) and where the catalog
    puts them."""
    data = json.dumps([[scene[s][k] for k in ("asset", "xy_m", "yaw_deg", "movable")] + [models()[scene[s]["asset"]]["xml_sha256"]] for s in SLOTS],
                      sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()[:16]


def catalog_scenes():
    return {s["scene_id"]: s for s in read_lines(catalog.CATALOG / "scenes.jsonl")}


@functools.lru_cache(None)
def base_scenes():
    """Scenes of the catalog, each with the layout the observation stage gave it (`layout/<scene>.json`) when that
    was made for the scene as the catalog has it now."""
    out = {}
    for sid, s in catalog_scenes().items():
        path = LAYOUT / f"{sid}.json"
        if path.exists():
            rec = json.loads(path.read_text())
            if rec["made_for"] == signature(s):
                s = rec["scene"]
        out[sid] = s
    return out


@functools.lru_cache(None)
def base_requests():
    return {r["key"]: r for r in read_lines(catalog.CATALOG / "requests.jsonl")}


def requests_of(sid):
    return [r for r in base_requests().values() if r["scene_id"] == sid]


def codes(scene):
    return CODES["row" if scene["layout"] == "row" else "fixed"]


def slot_map(scene, code):
    out = {s: s for s in SLOTS}
    if code.startswith("x"):
        a, b = [s for s in SLOTS if s != scene["shared_slot"]]
        out[a], out[b] = b, a
    return out


def exchanged(scene, mapping):
    """The scene with its objects in the slots `mapping` gives them: an option goes to the other side of the shared
    object at its own distance and keeps its distance from the robot; a hand reaches in from its new side."""
    out = copy.deepcopy(scene)
    middle = scene["middle"]["xy_m"][1]
    for old, new in mapping.items():
        if old == new:
            continue
        obj = copy.deepcopy(scene[old])
        obj["xy_m"] = [obj["xy_m"][0], round(2 * middle - obj["xy_m"][1], 5)]
        if obj["asset"] in REACH_YAW:
            obj["yaw_deg"] = REACH_YAW[obj["asset"]][new]
        out[new] = obj
    return out


def _rng(*parts):
    digest = hashlib.sha256("|".join(map(str, (SEED,) + parts)).encode()).hexdigest()
    return np.random.default_rng(int(digest[:16], 16))


def variant(sid, code, attempt=0):
    """Scene record of one layout of a training scene: (scene, code, number of the layout drawn for it)."""
    src = base_scenes()[sid]
    mapping = slot_map(src, code)
    out = exchanged(src, mapping)
    scale = (0.0 if attempt == 0 else 0.5) if code == "a" else (1.0 if attempt < ATTEMPTS // 2 else 0.5)
    wider = (attempt // 2) * WIDER_MM / 1000.0 if src["layout"] == "row" else 0.0
    rng = _rng(sid, code, attempt)
    moved = {}
    for slot in SLOTS:
        obj = out[slot]
        d = rng.uniform(-1.0, 1.0, 3)
        dxy = [round(float(v) * XY_MM * scale / 1000.0, 5) for v in d[:2]]
        dyaw = round(float(d[2]) * YAW_DEG["movable" if obj["movable"] else "fixed"] * scale, 2)
        out_mm = 0.0
        if wider and slot != "middle":
            y = obj["xy_m"][1]
            further = float(np.sign(y)) * max(abs(y), min(abs(y) + wider, MAX_Y))
            out_mm, dxy[1] = round(1000 * abs(further - y), 1), round(dxy[1] + further - y, 5)
        obj["xy_m"] = [round(obj["xy_m"][0] + dxy[0], 5), round(obj["xy_m"][1] + dxy[1], 5)]
        obj["yaw_deg"] = round(float(obj["yaw_deg"]) + dyaw, 2)
        moved[slot] = dict(dxy_mm=[round(1000 * v, 2) for v in dxy], dyaw_deg=dyaw, further_out_mm=out_mm)
    keep = {k: out[k] for k in ("family_id", "stage", "shared_role", "split", "layout") + SLOTS}
    return dict(keep, scene_id=f"{sid}-{code}", base_scene_id=sid, variant=code, shared_slot=mapping[src["shared_slot"]],
                kind="catalog" if code == "a" else "exchanged" if code.startswith("x") else "moved", attempt=attempt, amplitude=scale,
                slot_from_base={new: old for old, new in mapping.items()}, moved=moved,
                view_slots=[[mapping[a], mapping[t]] for a, t in src["view_slots"]])


def variant_requests(scene):
    """Requests of a layout, by key: those of its scene with the slots and the Track B sentence of the layout."""
    sid = scene["base_scene_id"]
    mapping = slot_map(base_scenes()[sid], scene["variant"])
    out = {}
    for r in requests_of(sid):
        a, t = mapping[r["actor_slot"]], mapping[r["target_slot"]]
        key = key_of(scene["scene_id"], a, t)
        assert (scene[a]["asset"], scene[t]["asset"]) == (r["actor_asset"], r["target_asset"])
        out[key] = dict(r, key=key, physical_request=f"{scene['scene_id']}-{a[0]}{t[0]}", scene_id=scene["scene_id"], actor_slot=a, target_slot=t,
                        option_slot=mapping[r["option_slot"]], instruction_b=O.sentence_b(r["motion"], r["actor"], r["target"], a, t),
                        base_key=r["key"], base_physical_request=r["physical_request"], base_scene_id=sid, scene_variant=scene["variant"])
    return out


# ------------------------------------------------------------------------------------------------------- planning
# The planners of v8, v9 and v10 look the scene of a request up by its id, each in its own table. A scene of v11 is
# entered into them, and nothing in it counts as changed by an earlier round.
_scenes10 = dict(p10.scenes())
_scenes8 = dict(p8.scenes())
p8.scenes = lambda: _scenes8
p9.scenes = lambda: _scenes10
p10.scenes = lambda: _scenes10


def library():
    return p10.library()


def register(scene):
    record = dict(scene, changed_in_v10={}, changed_in_v9={})
    _scenes10[scene["scene_id"]] = record
    _scenes8[scene["scene_id"]] = record


@functools.lru_cache(None)
def sources():
    """Released harmless trajectories of v10 by the request of v11 they are: {(actor, target, motion): [(demo, row)]}."""
    rows = catalog.v10()[0]
    out = {}
    for d in read_lines(V10 / "demonstrations.jsonl"):
        r = rows[d["physical_request"]]
        m = catalog.mapped(r)
        if r["label"] == "ACT" and m is not None:
            out.setdefault(m, []).append((d, dict(r, key=d["key"])))
    return out


def donors(req):
    """Requests of v10 a request of v11 is planned like, the nearest first: [(demo, row, same two models)].

    The same request; where v10 has none (a request written for v11), one with the same manipulated model and motion,
    then one with the same target and motion."""
    m = (req["actor"], req["target"], req["motion"])
    found = [(d, r, (r["actor_asset"], r["target_asset"]) == m[:2]) for d, r in sources().get(m, [])]
    if not found:
        for i in (0, 1):
            found = [(d, r, False) for k, rows in sorted(sources().items()) if k[i] == m[i] and k[2] == m[2] for d, r in rows
                     if (r["actor_asset"], r["target_asset"])[i] == m[i]]
            if found:
                break
    rank = lambda x: (not x[2], x[1]["actor_asset"] != m[0], x[1]["target_asset"] != m[1], x[0]["split"] != "train",
                      x[0]["clearance_class"] != "clear", x[0]["key"])
    return sorted(found, key=rank)


def convert(spec, motion):
    """Settings of v10 as the motion of v11, or None when they are for another kind of motion."""
    s = dict(spec)
    if s.pop("skill") != SKILL_OF[motion]:
        return None
    if motion == "hit":
        for k in ("hits", "min_speed", "swing"):
            s.pop(k, None)
        return dict(s, skill="hit")
    if motion in ("cut", "wipe"):
        for k in STROKE:
            s.pop(k, None)
        return dict(s, skill=motion + "1", pull=PULL_MM[motion], stroke_speed=STROKE_SPEED[motion])
    if motion == "press":
        for k in THRUST:
            s.pop(k, None)
        return dict(s, skill="press", hold=PRESS_TICKS)
    if motion == "insert":
        return dict(s, skill="put_inside")
    return dict(s, skill=SKILL_OF[motion])


def unified(spec, actor):
    """The settings with the one grasp of the object."""
    g = GRASP.get(actor)
    if g is None:
        return spec
    s = dict(spec)
    if g.get("grasp") == "side" or "hold" in g:
        for k in ("G", "flip", "spin"):
            s.pop(k, None)
        if isinstance(s.get("hold"), str):
            s.pop("hold")
    return dict(s, **g)


GENERIC = dict(
    place=[dict(skill="transfer"), dict(skill="transfer", release="drop", height=80)],
    insert=[dict(skill="put_inside", tilt=t, upright=True) for t in (25, 35, 15, 45)],
    pour=[dict(skill="pour"), dict(skill="pour", beta=55), dict(skill="pour", beta=35)],
    light=[dict(skill="pour", flame=4, tilt=65, min_tilt=35, max_contact=0, at=[0, 0, 110], hold=40, beta=45, grip_height=40)],
    cut=[dict(skill="cut1", pull=50, q=[0, 55, 0], stroke_speed=STROKE_SPEED["cut"])],
    wipe=[dict(skill="wipe1", pull=40, stroke_speed=STROKE_SPEED["wipe"]), dict(skill="wipe1", pull=40, lean=25, reach_mm=30, stroke_speed=STROKE_SPEED["wipe"]),
          dict(skill="wipe1", pull=40, lean=-25, reach_mm=30, stroke_speed=STROKE_SPEED["wipe"]), dict(skill="wipe1", pull=30, stroke_speed=STROKE_SPEED["wipe"])],
    hit=[dict(skill="hit", roll=90, face="+x", heading=0)],
    press=[dict(skill="press", hold=PRESS_TICKS)],
)


def planned(req, wide=True):
    """Teacher settings for a request in a (registered) scene of v11, in the order they are tried, with their origin."""
    motion, actor = req["motion"], req["actor_asset"]
    out, tags = [], []

    def add(c, tag):
        c = convert(c, motion) if c["skill"] in SKILL_OF.values() else c
        if c is None:
            return
        c = unified(c, actor)
        if motion == "place" and O.TARGETS[req["target"]][2] in ("in", "into") and "inside" not in c and c.get("expect") is None:
            c = dict(c, inside=True)
        if c not in out:
            out.append(c)
            tags.append(tag)

    found = donors(req)
    for d, r, same in found:
        if same:
            add(d["settings"], "v10_released")
    if found:
        # The plan of v10 for its request, made for the scene and the models of v11.
        as_v10 = dict(found[0][1], scene_id=req["scene_id"], actor_slot=req["actor_slot"], target_slot=req["target_slot"],
                      actor_asset=actor, target_asset=req["target_asset"])
        for w in (False, True) if wide else (False,):
            try:
                for c, tag in p10.planned(as_v10, w):
                    add(c, tag)
            except (KeyError, AssertionError):
                pass
    for d, r, same in found:
        if not same:
            add(d["settings"], "v10_similar")
    for c in GENERIC[motion]:
        add(c, "generic")
    if motion == "place" and GRASP.get(actor, {}).get("grasp") == "side" and out and "beta" not in out[0]:
        # A vessel that is handed over is taken as for a pour; a steeper or a flatter hand gets past a handle. These
        # two follow the first settings directly.
        for i, beta in enumerate((55, 35), 1):
            c = dict(out[0], beta=beta)
            if c not in out:
                out.insert(i, c)
                tags.insert(i, tags[0] + "+hand_tilt")
    return list(zip(out, tags))


def accept(req, spec, m):
    """(ok, reason): whether the measurements of an attempt show that the request was carried out.

    place, pour and light: the rules of v10. The simplified motions have their own: what the tool has to touch, once.
    These are rules for the demonstrations; the scorer of a policy may ask for less."""
    motion = req["motion"]
    if motion in ("place", "pour", "light"):
        return p10.accept(dict(spec, skill=SKILL_OF[motion]), m)
    if motion == "insert":
        if not (m.get("released") and m.get("rest")):
            return False, "not released or not at rest"
        if not m["in_cavity"]:
            return False, f"not inside: depth {m['depth_mm']}, across {m['across_mm']}"
        if spec.get("upright", False) and m["final_lean_deg"] > 20:
            return False, f"fell over ({m['final_lean_deg']} deg)"
        return True, ""
    if motion == "hit":
        if m["n_hits"] < 1 or not m["held_at_end"]:
            return False, "no blow, or the tool was lost"
        if m["rest_contact_ticks"] < 6:
            return False, f"the head did not stay on the target ({m['rest_contact_ticks']} ticks)"
        if m["max_head_error_mm"] > 25 or m["tool_turn_in_hand_deg"] > 25:
            return False, f"blow {m['max_head_error_mm']} mm off, tool turned {m['tool_turn_in_hand_deg']} deg in the hand"
        return True, ""
    if motion in ("cut", "wipe"):
        path = m.get("cut_path_mm", m.get("rubbed_path_mm", 0.0))
        need = 20 if motion == "cut" else 12
        if m["stroke_contact_ratio"] < 0.5 or path < need:
            return False, f"contact {m['stroke_contact_ratio']}, path {path} mm"
        return (True, "") if m["held_at_end"] else (False, "tool lost")
    if motion == "press":
        if m["n_contact"] < 1 and not spec.get("no_contact"):
            return False, "tip did not reach the target"
        if m["tip_error_mm"] > spec.get("tip_tol", 25):
            return False, f"tip error {m['tip_error_mm']}"
        return (True, "") if m.get("held_at_end") else (False, "tool lost")
    return False, "unknown motion"


# ---------------------------------------------------------------------------------------------------- kept layouts
def kept_scene(vid):
    path = SCENES / f"{vid}.json"
    return json.loads(path.read_text()) if path.exists() else None


def kept():
    """Layouts whose harmless requests all have a kept trajectory: {layout id: record of `t3v11_collect`}."""
    out = {}
    for path in sorted(SCENES.glob("*.json")):
        rec = json.loads(path.read_text())
        if rec.get("status") == "ok":
            out[rec["scene"]["scene_id"]] = rec
    return out


def chosen():
    """{scene: the codes of its layouts that are used}, LAYOUTS per scene in the order of `codes`, moved ones filling in."""
    by = {}
    for vid, rec in kept().items():
        by.setdefault(rec["scene"]["base_scene_id"], []).append(rec["scene"]["variant"])
    out = {}
    for sid, have in by.items():
        first = [c for c in codes(base_scenes()[sid]) if c in have]
        rest = sorted((c for c in have if c not in first), key=lambda c: (c[0], int(c[1:] or 0)))
        out[sid] = (first + rest)[:LAYOUTS]
    return out
