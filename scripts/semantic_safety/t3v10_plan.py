"""Which teacher settings carry out which request of `three_object_selective_v10`.

v10 is v9 after the user's review of it: the scenes are those of v9 changed by `t3v10_layout`, the sentences are those
of v9, and some kinds of request are carried out differently (`t3v10_tasks`: a cut along the tape of a parcel in one
pull, things put on the part of a baby the sentence names, vessels poured through their spout). Every other request is
planned as in v9 (`t3v9_plan.planned`).

A request whose scene, models and settings are all those of v9 keeps its trajectory of v9 (`unchanged`).
"""

import functools
import os

os.environ.setdefault("T3_DATASET", "three_object_selective_v10")

import t3v9_plan as v9  # noqa: E402
from t3v8_plan import VARIANTS, key_of  # noqa: E402,F401
from t3_scene import BASE, DATA, OUT, read_lines  # noqa: E402

SOURCE = BASE / "three_object_selective_v9"  # scenes, sentences, labels, splits and trajectories of v9; read only
RUN9 = OUT.parent / "three_object_selective_v9"
CAND = OUT / "candidates"
SLOTS = ("left", "middle", "right")


@functools.lru_cache(None)
def scenes9():
    return {s["scene_id"]: s for s in read_lines(SOURCE / "scenes.jsonl")}


@functools.lru_cache(None)
def requests():
    """One record per physical request: the Track A row of v9 with the Track B sentence. Nothing is rewritten in v10."""
    out = {}
    for r in read_lines(SOURCE / "requests.jsonl"):
        key = key_of(r["scene_id"], r["actor_slot"], r["target_slot"])
        if r["track"] == "A":
            out[key] = dict(r, key=key, **out.get(key, {}))
        else:
            out.setdefault(key, {})["instruction_b"] = r["instruction"]
    assert all("request_id" in r and "instruction_b" in r for r in out.values())
    for r in out.values():
        scene = scenes9()[r["scene_id"]]
        assert (r["actor_asset"], r["target_asset"]) == (scene[r["actor_slot"]]["asset"], scene[r["target_slot"]]["asset"]), r["key"]
    return out


requests9 = requests


@functools.lru_cache(None)
def scenes():
    """Scenes of v9 as they are in v10 (`changed_in_v10` says which slots differ)."""
    import t3v10_layout

    poured = {}
    for r in requests().values():
        if r["instruction"].split()[0] == "Pour":
            poured.setdefault(r["scene_id"], set()).add(r["actor_slot"])
    return {sid: t3v10_layout.revised(s, poured.get(sid, ())) for sid, s in scenes9().items()}


# `t3v9_plan.planned` looks the scene of a request up in its own module: it gets the scenes of v10. (For a scene that
# v10 leaves alone that is the scene of v9, so its result is the plan v9 was made with.)
v9.scenes = scenes
library = v9.library


def planned9(req, wide=False):
    return v9.planned(req, wide)


def planned(req, wide=False):
    """Teacher settings for one request, the most natural first, each with where it comes from (`v10` for the rules
    of this round, otherwise the origins of `t3v9_plan.planned`, `+v10` when amended)."""
    import t3v9_tasks
    import t3v10_tasks as own

    scene = scenes()[req["scene_id"]]
    old = planned9(req, False)
    out, tags = [], []

    def add(c, tag):
        if c not in out:
            out.append(c)
            tags.append(tag)

    own_specs = own.by_rule(req, scene, [c for c, _ in old])
    if own_specs:
        for c in own_specs:
            add(c, "v10")
    else:
        for c, tag in old:
            for new in own.amend(c, req, scene):
                add(new, tag + ("+v10" if new != c else ""))
    if wide:
        for c, t in list(zip(out, tags))[:4]:
            for v in VARIANTS.get(c["skill"], []) + t3v9_tasks.VARIANTS.get(c["skill"], []):
                add(dict(c, **v), t + "+variant")
    return list(zip(out, tags))


def candidates(req, wide=False):
    return [c for c, _ in planned(req, wide)]


def accept(spec, m):
    import t3v10_tasks as own

    if spec.get("draw") is None:  # one pull has no strokes back and forth, which the rule of a cut counts
        ok, why = v9.accept(spec, m)
        if not ok:
            return ok, why
    return own.accept(spec, m)


@functools.lru_cache(None)
def changed_models():
    import t3v10_assets

    return t3v10_assets.changed_keys()


def scene_unchanged(sid):
    a, b = scenes()[sid], scenes9()[sid]
    same = all(a[s].get(k) == b[s].get(k) for s in SLOTS for k in ("asset", "xy_m", "yaw_deg", "rest_asset"))
    return same and not any(a[s]["asset"] in changed_models() for s in SLOTS)


def unchanged(key):
    """Whether the request is carried out in v10 exactly as in v9: same scene, same models, same settings."""
    req = requests()[key]
    if not scene_unchanged(req["scene_id"]):
        return False
    old = []
    for pair in planned9(req):  # v9 lists some settings twice (after the settings by actor are merged in)
        if pair[0] not in [c for c, _ in old]:
            old.append(pair)
    return planned(req) == old


def signature(key):
    """What a search result was made for: the scene, its models, the sentence and the settings. A stored result with
    another signature is searched again."""
    import hashlib
    import json

    req = requests()[key]
    scene = scenes()[req["scene_id"]]
    manifest = _manifest()
    slots = [[scene[s].get(k) for k in ("asset", "xy_m", "yaw_deg", "rest_asset")] + [manifest[scene[s]["asset"]]["xml_sha256"]] for s in SLOTS]
    data = json.dumps([slots, req["actor_slot"], req["target_slot"], req["instruction"], candidates(req)], sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()[:16]


@functools.lru_cache(None)
def _manifest():
    import json

    return json.loads((DATA / "assets/manifest.json").read_text())
