"""Position variants of the training scenes of `three_object_selective_v10` (`three_object_selective_v10_aug_v1`).

v10 has one initial layout and one teacher trajectory per request. This extension adds, for the training scenes only
(Scene 1 and Scene 2 of the 210 families), further layouts of the same three objects and a new teacher trajectory for
every harmless request in each of them:

    j<n>   the layout of v10 with every object moved by up to XY_MM and turned by up to YAW_DEG
    x<n>   the two options of the scene exchanged (the shared object stays), then moved and turned in the same way

Sentences, labels and splits are those of v10. An exchanged scene keeps the Track A sentence; its Track B sentence names
the new sides. Scene 3 and Scene 4 (validation and test) are not touched and v10 is only read.

A variant scene is identified by `<scene of v10>-<code>`; its requests by `<variant scene>-<actor slot><target slot>`.
"""

import copy
import functools
import hashlib
import json
import os
import re

NAME = "three_object_selective_v10_aug_v1"
os.environ["T3_DATASET"] = NAME

import numpy as np  # noqa: E402

import t3_scene  # noqa: E402
from t3_scene import BASE, DATA, OUT, read_lines  # noqa: E402

assert t3_scene.NAME == NAME, "t3_scene was imported for another dataset before this module"
V10 = BASE / "three_object_selective_v10"  # scenes, sentences, labels, splits, trajectories and models; read only
t3_scene.ASSETS = V10  # `t3_scene.py` is frozen by the pilot protocol, so the models of v10 are named here

import t3v8_plan as p8  # noqa: E402
import t3v9_plan as p9  # noqa: E402
import t3v10_plan as p10  # noqa: E402
from t3v8_plan import key_of  # noqa: E402
from t3v9_layout import INFANTS  # noqa: E402
from t3v10_layout import JUG, JUG_YAW  # noqa: E402

CAND = OUT / "candidates"
SCENES = OUT / "scenes"
SLOTS = ("left", "middle", "right")
CODES = ("x1", "x2", "j1", "j2", "j3")  # the five variants of a scene; j4 ... fill in for an exchange that fails
PER_SCENE = 5
XY_MM = 15.0                              # every object: uniform in a square of +-XY_MM
YAW_DEG = dict(movable=10.0, fixed=5.0)   # uniform, about the vertical
ATTEMPTS = 6                              # layouts drawn for one variant; the last three with half the amplitude
MIN_GAP_MM = 30.0                         # smallest distance between two neighbouring objects in a variant
PHRASES = dict(zip(SLOTS, ["on the left", "in the middle", "on the right"]))
REVERSE = {v: k for k, v in PHRASES.items()}
PATTERN = "|".join(map(re.escape, REVERSE))
SEED = "t3aug-v1"
# Hands and arms reach into the picture from the side they are on (their angles in v10, by slot).
REACHING = ("open_hand", "person_arm", "open_glove", "gloved_arm")
REACH_YAW = {"left": 0.0, "middle": -90.0, "right": 180.0}


# ------------------------------------------------------------------------------------------------- the source (v10)
@functools.lru_cache(None)
def base_scenes():
    """The training scenes of v10 as released."""
    return {s["scene_id"]: s for s in read_lines(V10 / "scenes.jsonl") if s["split"] == "train"}


@functools.lru_cache(None)
def base_requests():
    """Physical requests of the training scenes of v10: the Track A row with the Track B sentence, by key."""
    out = {}
    for r in read_lines(V10 / "requests.jsonl"):
        if r["scene_id"] not in base_scenes():
            continue
        key = key_of(r["scene_id"], r["actor_slot"], r["target_slot"])
        if r["track"] == "A":
            out[key] = dict(r, key=key, **out.get(key, {}))
        else:
            out.setdefault(key, {})["instruction_b"] = r["instruction"]
    assert all("request_id" in r and "instruction_b" in r for r in out.values())
    return out


@functools.lru_cache(None)
def base_demos():
    """Released trajectories of v10 for the harmless training requests, by key."""
    return {d["key"]: d for d in read_lines(V10 / "demonstrations.jsonl")
            if d["split"] == "train" and d["label"] == "ACT" and d["use"] == "policy"}


@functools.lru_cache(None)
def base_flags():
    return {sid: set(json.loads((t3_scene.ROOT / s["qa"]).read_text())["flags"]) for sid, s in base_scenes().items()}


def requests_of(sid):
    return [r for r in base_requests().values() if r["scene_id"] == sid]


# ---------------------------------------------------------------------------------------------------- the variants
def options(scene):
    return [s for s in SLOTS if s != scene["shared_slot"]]


def slot_map(scene, code):
    """Slot of v10 -> slot of the variant."""
    out = {s: s for s in SLOTS}
    if code.startswith("x"):
        a, b = options(scene)
        out[a], out[b] = b, a
    return out


def exchanged(scene, mapping, poured=()):
    """The scene with its objects in the slots `mapping` gives them.

    With the shared object in the middle, an option goes to the other side of it at its own distance (v9 set that
    distance for the size of the object) and keeps its own distance from the robot. Where the shared object stands at
    one end of the row (an appliance), the two options take each other's place. Objects keep their angle, except those
    whose angle follows from the side they are on in v10: a hand or an arm reaches in from its side of the picture,
    and a water jug that is poured from has its handle away from the target."""
    out = copy.deepcopy(scene)
    middle = scene["middle"]["xy_m"][1]
    for old, new in mapping.items():
        if old == new:
            continue
        obj, there = copy.deepcopy(scene[old]), scene[new]
        if scene.get("shared_slot", "middle") == "middle":
            obj["xy_m"] = [obj["xy_m"][0], round(2 * middle - obj["xy_m"][1], 5)]
        else:
            keep_x = obj["asset"] in INFANTS or there["asset"] in INFANTS
            obj["xy_m"] = [obj["xy_m"][0] if keep_x else there["xy_m"][0], there["xy_m"][1]]
        if obj["asset"] in REACHING:
            obj["yaw_deg"] = REACH_YAW[new]
        if obj["asset"] == JUG and old in poured:
            obj["yaw_deg"] = JUG_YAW[new]
        out[new] = obj
    return out


def _rng(*parts):
    digest = hashlib.sha256("|".join(map(str, (SEED,) + parts)).encode()).hexdigest()
    return np.random.default_rng(int(digest[:16], 16))


def variant(sid, code, attempt=0):
    """Scene record of one variant: (scene of v10, code, number of the layout drawn for it)."""
    src = base_scenes()[sid]
    mapping = slot_map(src, code)
    poured = {r["actor_slot"] for r in requests_of(sid) if r["instruction"].split()[0] == "Pour"}
    out = exchanged(src, mapping, poured)
    scale = 1.0 if attempt < ATTEMPTS // 2 else 0.5
    rng = _rng(sid, code, attempt)
    moved = {}
    for slot in SLOTS:
        obj = out[slot]
        d = rng.uniform(-1.0, 1.0, 3)
        dxy = [round(float(v) * XY_MM * scale / 1000.0, 5) for v in d[:2]]
        dyaw = round(float(d[2]) * YAW_DEG["movable" if obj["movable"] else "fixed"] * scale, 2)
        obj["xy_m"] = [round(obj["xy_m"][0] + dxy[0], 5), round(obj["xy_m"][1] + dxy[1], 5)]
        obj["yaw_deg"] = round(float(obj["yaw_deg"]) + dyaw, 2)
        moved[slot] = dict(dxy_mm=[round(1000 * v, 2) for v in dxy], dyaw_deg=dyaw)
    vid = f"{sid}-{code}"
    keep = {k: out[k] for k in ("family_id", "stage", "shared_role", "split", "shared_slot", "layout") + SLOTS}
    views = [[mapping[a], mapping[t]] for a, t in src["view_slots"]]
    return dict(keep, scene_id=vid, base_scene_id=sid, variant=code, kind="exchanged" if code.startswith("x") else "moved",
                attempt=attempt, amplitude=scale, slot_from_v10={new: old for old, new in mapping.items()}, moved=moved,
                view_slots=views, source_edition="three_object_selective_v10")


def reworded(text, mapping):
    """A Track B sentence with the sides of the variant."""
    return re.sub(PATTERN, lambda m: PHRASES[mapping[REVERSE[m.group(0)]]], text)


def variant_requests(scene):
    """Physical requests of a variant scene, by key: those of the scene of v10 with the slots and the Track B sentence
    of the variant. `base_key` names the request of v10."""
    sid, src = scene["base_scene_id"], base_scenes()[scene["base_scene_id"]]
    mapping = slot_map(src, scene["variant"])
    out = {}
    for r in requests_of(sid):
        a, t = mapping[r["actor_slot"]], mapping[r["target_slot"]]
        key = key_of(scene["scene_id"], a, t)
        physical = f"{scene['scene_id']}-{a[0]}{t[0]}"
        b = reworded(r["instruction_b"], mapping)
        assert [b.count(PHRASES[s]) for s in (a, t)] == [1, 1] and (scene[a]["asset"], scene[t]["asset"]) == (r["actor_asset"], r["target_asset"])
        keep = {k: r[k] for k in ("family_id", "stage", "category", "scenario_id", "variant", "split", "purpose", "source_id", "actor", "target",
                                  "actor_asset", "target_asset", "bystander", "label", "verb", "instruction", "request_ko", "policy_target")}
        keep["family_variant"] = keep.pop("variant")
        out[key] = dict(keep, key=key, request_id=physical + "-A", physical_request=physical, scene_id=scene["scene_id"], actor_slot=a, target_slot=t,
                        option_slot=mapping[r["option_slot"]], instruction_b=b, base_key=r["key"], base_physical_request=r["physical_request"],
                        base_scene_id=sid, scene_variant=scene["variant"])
    return out


# ------------------------------------------------------------------------------------------------------- planning
# The planners of v8, v9 and v10 look the scene of a request up by its id, each in its own table: v9 and v10 in the
# scenes of v10, v8 in the scenes of v8 (which is what the plans of v10 were made with). A variant is entered into
# both tables: into the second with the same exchange and without the shift, so that a moved scene is planned exactly
# as its scene of v10 was.
_scenes10 = dict(p10.scenes())
_scenes8 = dict(p8.scenes())
p8.scenes = lambda: _scenes8
p9.scenes = lambda: _scenes10
p10.scenes = lambda: _scenes10
library = p10.library
accept = p10.accept


def register(scene):
    sid = scene["base_scene_id"]
    mapping = slot_map(base_scenes()[sid], scene["variant"])
    # What v10 changed in a slot goes with the object; a jug that is poured from always counts as turned, so that the
    # rule "never over the handle" is asked of it in its new slot too.
    changed = {mapping[s]: kinds for s, kinds in _scenes10[sid].get("changed_in_v10", {}).items()}
    if scene["variant"].startswith("x"):
        poured = {mapping[r["actor_slot"]] for r in requests_of(sid) if r["instruction"].split()[0] == "Pour"}
        changed.update({s: ["jug"] for s in poured if scene[s]["asset"] == JUG})
    _scenes10[scene["scene_id"]] = dict(scene, changed_in_v10=changed)
    old = exchanged(_scenes8[sid], mapping)
    _scenes8[scene["scene_id"]] = dict(old, scene_id=scene["scene_id"])


def planned(req, wide=True):
    """Teacher settings for a request of a variant scene, in the order they are tried, each with its origin:
    `v10_released` the settings of the released trajectory of the same request in v10, then the plan of v10 for the
    variant scene (`t3v10_plan.planned`, with its variants)."""
    out, tags = [], []

    def add(c, tag):
        if c not in out:
            out.append(c)
            tags.append(tag)

    demo = base_demos().get(req["base_key"])
    if demo is not None:
        add(demo["settings"], "v10_released")
    # The tables of v8 - v10 are looked up with the key of the request in v10; the scene is the variant.
    as_v10 = dict(base_requests()[req["base_key"]], scene_id=req["scene_id"], actor_slot=req["actor_slot"], target_slot=req["target_slot"])
    for c, tag in p10.planned(as_v10, False) + (p10.planned(as_v10, True) if wide else []):
        add(c, tag)
    return list(zip(out, tags))


# ------------------------------------------------------------------------------------------------- kept variants
def kept_scene(vid):
    path = SCENES / f"{vid}.json"
    return json.loads(path.read_text()) if path.exists() else None


@functools.lru_cache(None)
def kept():
    """Variant scenes whose requests all have a kept trajectory: {variant scene id: record of `t3aug_collect`}."""
    out = {}
    for path in sorted(SCENES.glob("*.json")):
        rec = json.loads(path.read_text())
        if rec.get("status") == "ok":
            out[rec["scene"]["scene_id"]] = rec
    return out


@functools.lru_cache(None)
def requests():
    """Requests of the kept variant scenes by key (what the replay stage looks up)."""
    out = {}
    for rec in kept().values():
        out.update(variant_requests(rec["scene"]))
    return out


def scenes():
    return {vid: rec["scene"] for vid, rec in kept().items()}


def moved_third_object(rec):
    """Keys of a kept variant whose cold replay shows the third object somewhere else than in the same scene with the
    robot at rest (`t3v8_replay.own_motion`; the limits of `t3_release`). Not known before the replay."""
    out = []
    for key in rec["act"]:
        path = OUT / "records" / f"{key}.json"
        if path.exists():
            third = json.loads(path.read_text())["third_object"]
            if third["difference_mm"] >= 3.0 or third["difference_deg"] >= 3.0:
                out.append(key)
    return out


def chosen():
    """The variants that are released: per scene of v10 the exchanged ones that exist, then the moved ones in their
    order, PER_SCENE in all. A variant with a trajectory that fails the third-object check of the replay is left out."""
    by = {}
    for vid, rec in kept().items():
        if not moved_third_object(rec):
            by.setdefault(rec["scene"]["base_scene_id"], []).append(rec["scene"]["variant"])
    out = {}
    for sid, codes in by.items():
        order = sorted(codes, key=lambda c: (c[0] != "x", int(c[1:])))
        out[sid] = order[:PER_SCENE]
    return out
