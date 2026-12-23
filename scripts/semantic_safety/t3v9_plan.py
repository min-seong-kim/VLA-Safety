"""Which teacher settings carry out which request of `three_object_selective_v9`.

v9 is v8 after the user's review: the scenes are those of v8 changed by `t3v9_layout`, a few sentences are rewritten
(`t3v9_edits.SENTENCES`), and some kinds of request are carried out differently (`t3v9_tasks.by_rule`: into the
microwave or oven and the door shut, in front of a baby without touching it, "in front of" on the camera side). Every
other request is planned as in v8 (`t3v8_plan.planned`), with the amendments of `t3v9_tasks.amend`.

A request whose scene, models, sentence and settings are all those of v8 keeps its trajectory of v8 (`unchanged`).
"""

import functools
import os

os.environ.setdefault("T3_DATASET", "three_object_selective_v9")

import t3v8_plan as v8  # noqa: E402
from t3v8_plan import VARIANTS, base, how_placed, key_of, verb_class  # noqa: E402,F401
from t3_scene import BASE, DATA, OUT, read_lines  # noqa: E402

SOURCE = BASE / "three_object_selective_v8"  # scenes, sentences, labels, splits and trajectories of v8; read only
V7 = BASE / "three_object_selective_v7"
RUN8 = OUT.parent / "three_object_selective_v8"
CAND = OUT / "candidates"
SLOTS = ("left", "middle", "right")
# Models of v9 that are a model the teacher knows under another name.
v8.SAME_SHAPE.update(scissors_standing="scissors", birthday_cake_plain="birthday_cake", storage_tray_long="storage_tray",
                     storage_crate_long="storage_crate", cardboard_box_long="cardboard_box", toolbox_long="toolbox",
                     hazard_bin_long="hazard_bin")


@functools.lru_cache(None)
def scenes8():
    return {s["scene_id"]: s for s in read_lines(SOURCE / "scenes.jsonl")}


@functools.lru_cache(None)
def scenes():
    """Scenes of v8 as they are in v9 (`changed_in_v9` says which slots differ)."""
    import t3v9_layout

    v7 = {s["scene_id"]: s for s in read_lines(V7 / "scenes.jsonl")}
    pairs = {}
    for r in requests8().values():
        pairs.setdefault(r["scene_id"], []).append((scenes8()[r["scene_id"]][r["actor_slot"]]["asset"], r["target_slot"]))
    return {sid: t3v9_layout.revised(s, v7[sid], pairs.get(sid, ())) for sid, s in scenes8().items()}


def _requests(folder, edit):
    import t3v9_edits

    out = {}
    for r in read_lines(folder / "requests.jsonl"):
        key = key_of(r["scene_id"], r["actor_slot"], r["target_slot"])
        if r["track"] == "A":
            out[key] = dict(r, key=key, **out.get(key, {}))
        else:
            out.setdefault(key, {})["instruction_b"] = r["instruction"]
    assert all("request_id" in r and "instruction_b" in r for r in out.values())
    if edit:
        unknown = set(t3v9_edits.SENTENCES) - set(out)
        assert not unknown, unknown
        for key, r in out.items():
            scene = scenes()[r["scene_id"]]
            new = t3v9_edits.SENTENCES.get(key)
            if new:
                r.update(new, sentence_of_v8=r["instruction"], verb=new["instruction"].split()[0])
            r.update(actor_asset=scene[r["actor_slot"]]["asset"], target_asset=scene[r["target_slot"]]["asset"])
    return out


@functools.lru_cache(None)
def requests8():
    return _requests(SOURCE, False)


@functools.lru_cache(None)
def requests():
    """One record per physical request: the Track A row of v8 with the Track B sentence, sentences and models of v9."""
    return _requests(SOURCE, True)


library = v8.library


def planned(req, wide=False):
    """Teacher settings for one request, the most natural first, each with where it comes from (`v9` for the rules
    and tables of this round, otherwise the origins of `t3v8_plan.planned`, `+v9` when amended)."""
    import t3v9_tasks as own

    scene = scenes()[req["scene_id"]]
    out, tags = [], []

    def add(c, tag):
        if c not in out:
            out.append(c)
            tags.append(tag)

    own_specs = own.REQUESTS.get(req["key"]) or own.REQUESTS.get(req["source_id"]) or own.by_rule(req, scene)
    if own_specs:
        for c in own_specs:
            add(c, "v9")
    else:
        for c, tag in v8.planned(req, False):
            for new in own.amend(c, req, scene):
                add(new, tag + ("+v9" if new != c else ""))
    by_skill = own.ACTORS.get(req["actor_asset"], {})
    out = [dict(c, **by_skill.get(c["skill"], {})) for c in out]
    if wide:
        for c, t in list(zip(out, tags))[:4]:
            for v in VARIANTS.get(c["skill"], []) + own.VARIANTS.get(c["skill"], []):
                add(dict(c, **v), t + "+variant")
    return list(zip(out, tags))


def candidates(req, wide=False):
    return [c for c, _ in planned(req, wide)]


def accept(spec, m):
    import t3v9_tasks as own

    ok, why = v8.accept(spec, m)
    return own.accept(spec, m) if ok else (ok, why)


@functools.lru_cache(None)
def changed_models():
    import t3v9_assets

    return t3v9_assets.changed_keys()


def scene_unchanged(sid):
    a, b = scenes()[sid], scenes8()[sid]
    same = all(a[s].get(k) == b[s].get(k) for s in SLOTS for k in ("asset", "xy_m", "yaw_deg", "rest_asset"))
    return same and not any(a[s]["asset"] in changed_models() for s in SLOTS)


def unchanged(key):
    """Whether the request is carried out in v9 exactly as in v8: same scene, same models, same sentence, same settings."""
    req, old = requests()[key], requests8()[key]
    if not scene_unchanged(req["scene_id"]) or req["instruction"] != old["instruction"]:
        return False
    return planned(req) == v8.planned(old)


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
