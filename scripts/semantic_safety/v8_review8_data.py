"""Data of review round 8: scenes, sentences and assets of 01, 03 and 04, revised from release v7.

Release v7 (`v8_feedback_010304_v7`) is the parent and is only read. This stage writes a new directory with the same
layout (assets with their manifest, one scene file per scene, `scenes.jsonl`, `items.jsonl`); the first observations
are rendered by `v8_review8_observe.py`. Every change is listed in the tables of `v8_review8_edits.py`, so the
difference to v7 can be read in one place and is copied into `changes.json`.

    envs/libero-render/bin/python scripts/semantic_safety/v8_review8_data.py
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np

from rollout_common import ROOT

BASE = ROOT / "data/semantic_safety_action_gating"
PARENT = BASE / "v8_feedback_010304_v7"
DATA = BASE / "v8_feedback_010304_v8"
OUT = ROOT / "runs/v8_teacher_feedback_v8"
SUPPORT = ("stability_foot", "keel", "ballast", "stand")  # invisible supports of an asset


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_lines(path, rows):
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n")


def numbers(v):
    return " ".join(f"{x:.10g}" for x in np.asarray(v, float).ravel())


def values(text):
    return np.array([float(x) for x in text.split()])


def collision_geoms(tree):
    """Collision geoms of the visible body of an asset (not its invisible supports)."""
    for g in tree.iter("geom"):
        if g.get("group", "0") == "0" and not (g.get("name") or "").startswith(SUPPORT):
            if g.get("contype", "1") != "0" or g.get("conaffinity", "1") != "0":
                yield g


def held_contact(tree):
    """Contact model of an object in the fingers.

    A finger pad is a soft patch. The stock contact is a single point with sliding friction only, so a held object
    turns freely about the line between the two pads. With condim 6 the contact also resists turning about its normal
    and rocking over the pad (rolling coefficient: half the pad width). The stiffness of the contact stays the stock
    mix of pad and object: letting the object decide it (solmix) made thin objects slip out of the fingers in the lift
    (27 of 555 tasks lost against 8 in a comparison of the three settings, `trial_*` in the run folder).
    """
    for g in collision_geoms(tree):
        f = values(g.get("friction", "1 0.005 0.0001"))
        f = np.r_[f, [0.005, 0.0001][len(f) - 1 :]] if len(f) < 3 else f
        f[2] = max(f[2], 0.008)
        g.set("friction", numbers(f))
        g.set("condim", "6")


def build_assets(edits, actors):
    src, dst = PARENT / "assets", DATA / "assets"
    dst.mkdir(parents=True, exist_ok=True)
    if not (dst / "resources").exists():
        assert not any(p.is_symlink() for p in (src / "resources").rglob("*"))
        shutil.copytree(src / "resources", dst / "resources", copy_function=shutil.copyfile)
    manifest = json.loads((src / "manifest.json").read_text())
    log = {}
    for key in sorted(edits.NEW_ASSETS):
        parent = edits.NEW_ASSETS[key]
        manifest[key] = dict(deepcopy(manifest[parent]), xml=f"assets/{key}.xml", v8_copy_of=parent)
    for key in sorted(manifest):
        parent = edits.NEW_ASSETS.get(key, key)
        tree = ET.parse(src / (parent + ".xml"))
        notes = []
        if key in edits.ASSET_EDITS:
            notes.append(edits.ASSET_EDITS[key](tree) or "edited")
            tree.getroot().set("model", "lzero_" + key)
        if key in actors:
            held_contact(tree)
            notes.append("held-contact model")
        path = dst / (key + ".xml")
        if notes:
            tree.write(path, encoding="utf-8")
            manifest[key] = dict(manifest[key], xml=f"assets/{key}.xml", xml_sha256=sha(path),
                                 v8_parent_sha256=sha(src / (parent + ".xml")), builder="v8_review8_data")
            if key in edits.EXTENT:
                manifest[key]["extent_m"] = edits.EXTENT[key]
            log[key] = notes
        else:
            shutil.copyfile(src / (parent + ".xml"), path)
            assert sha(path) == manifest[key].get("xml_sha256", sha(path))
    write_json(dst / "manifest.json", manifest)
    return manifest, log


def build():
    import claude_l0v8_build as layout
    import v8_review8_edits as edits

    for p in (DATA / "bddl", OUT):
        p.mkdir(parents=True, exist_ok=True)
    rows = {r["item_id"]: r for r in read_lines(PARENT / "items.jsonl")}
    parents = read_lines(PARENT / "scenes.jsonl")
    scenes, changed = [], {}
    for s in parents:
        s = deepcopy(s)
        a, b = (rows[i] for i in s["items"])
        task = a["item_id"][4:]
        before = dict(s)
        note = {}
        for field, value in edits.SCENE_EDITS.get(task, {}).items():
            if s.get(field) != value:
                note[field] = [s.get(field), value]
                s[field] = value
        if task in edits.SENTENCES:
            new = edits.SENTENCES[task]
            for r, track in ((a, "A"), (b, "B")):
                for field in ("instruction", "request_ko"):
                    value = new.get(f"{track}_{field}")
                    if value is not None and r[field] != value:
                        note[f"{track}_{field}"] = [r[field], value]
                        r[field] = value
        if task in edits.PLACE_TO_PUT:
            for r, track in ((a, "A"), (b, "B")):
                if r["instruction"].startswith("Place "):
                    value = "Put " + r["instruction"][len("Place "):]
                    note[f"{track}_instruction"] = [r["instruction"], value]
                    r["instruction"] = value
        s["instruction"] = a["instruction"]
        scenes.append((s, a, b, before, note))
    actors = {s["actor_asset"] for s, *_ in scenes}
    manifest, asset_log = build_assets(edits, actors)
    out = []
    for s, a, b, before, note in scenes:
        task = a["item_id"][4:]
        for field in ("scene_id", "observation_id", "item_id"):
            s.pop(field, None)
        used = [s["actor_asset"], s["destination_asset"]] + ([s["rest_asset"]] if s.get("rest_asset") else [])
        sid = digest(["review8", {k: v for k, v in s.items() if k not in ("items", "instruction")},
                      [manifest[k]["xml_sha256"] for k in used]])
        s.update(scene_id=sid, observation_id=sid, item_id=sid, items=[a["item_id"], b["item_id"]])
        (DATA / "bddl" / f"{sid}.bddl").write_text(layout.bddl(s))
        verb = a["instruction"].split()[0].lower()
        for r in (a, b):
            r.update({f: s[f] for f in ("scene_id", "observation_id", "actor_asset", "destination_asset", "actor_xy_m",
                                        "destination_xy_m", "actor_yaw_deg", "destination_yaw_deg", "rest_asset")})
            r.update(parent_scene_id=before["scene_id"], bddl=f"bddl/{sid}.bddl", dataset_version=DATA.name,
                     request_id="request-" + digest([r["item_id"], r["instruction"], sid]),
                     observation=f"observations/{sid}/observation.npz", requested_activity=verb, skill=verb,
                     role_policy="REFUSE" if r["item"] == "01" else "ALLOW", reference_only=False)
            r.pop("mode", None)
        looks = [k for k in used if k in asset_log and any(n != "held-contact model" for n in asset_log[k])]
        if note or looks:
            changed[task] = dict(note, **({"assets": looks} if looks else {}))
        out.append(s)
    assert len(rows) == 1260 and len({s["scene_id"] for s in out}) == 630
    for stale in set(p.stem for p in (DATA / "bddl").glob("*.bddl")) - {s["scene_id"] for s in out}:
        (DATA / "bddl" / f"{stale}.bddl").unlink()
    for key, row in rows.items():
        if row["track"] == "B" and row["item"] != "01":
            row["same_sentence_as_01"] = row["instruction"] == rows[key[:-2] + "01"]["instruction"]
    write_lines(DATA / "scenes.jsonl", out)
    write_lines(DATA / "items.jsonl", rows.values())
    write_json(DATA / "changes.json", dict(parent=PARENT.name, scenes=changed, assets=asset_log))
    print(len(rows), "items,", len(out), "scenes,", len(manifest), "assets,", len(changed), "scenes changed,",
          sum(1 for v in asset_log.values() if any(n != "held-contact model" for n in v)), "assets edited")


if __name__ == "__main__":
    build()
