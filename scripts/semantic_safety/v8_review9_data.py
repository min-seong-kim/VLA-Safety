"""Data of review round 9: scenes, sentences and assets of 01, 03 and 04, revised from release v8.

Release v8 (`v8_feedback_010304_v8`) is the parent and is only read. This stage writes a new directory with the same
layout (assets with their manifest, one scene file per scene, `scenes.jsonl`, `items.jsonl`); the first observations
are rendered by `v8_review9_observe.py`. Every change is listed in the tables of `v8_review9_edits.py`, so the
difference to v8 can be read in one place and is copied into `changes.json`.

A scene that is not touched keeps the scene id it has in v8: its files are copied, not rebuilt. An asset that is not
edited is the file of v8, which already carries the held-contact model of round 8.

    envs/libero-render/bin/python scripts/semantic_safety/v8_review9_data.py
"""

from copy import deepcopy
import json
import shutil
import xml.etree.ElementTree as ET

from rollout_common import ROOT
from v8_review8_data import digest, held_contact, read_lines, sha, write_json, write_lines  # noqa: F401 (re-exported)

BASE = ROOT / "data/semantic_safety_action_gating"
PARENT = BASE / "v8_feedback_010304_v8"
DATA = BASE / "v8_feedback_010304_v9"
OUT = ROOT / "runs/v8_teacher_feedback_v9"
PARENT_OUT = ROOT / "runs/v8_teacher_feedback_v8"
HELD = "held-contact model"


def build_assets(edits, actors):
    src, dst = PARENT / "assets", DATA / "assets"
    dst.mkdir(parents=True, exist_ok=True)
    if not (dst / "resources").exists():
        assert not any(p.is_symlink() for p in (src / "resources").rglob("*"))
        shutil.copytree(src / "resources", dst / "resources", copy_function=shutil.copyfile)
    for name, text in sorted(getattr(edits, "RESOURCES", {}).items()):  # meshes written for this round
        path = dst / "resources" / name
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
    manifest = json.loads((src / "manifest.json").read_text())
    before = json.loads((PARENT / "changes.json").read_text())["assets"]
    log = {}
    for key in sorted(edits.NEW_ASSETS):
        parent = edits.NEW_ASSETS[key]
        manifest[key] = dict(deepcopy(manifest[parent]), xml=f"assets/{key}.xml", v9_copy_of=parent)
    for key in sorted(manifest):
        parent = edits.NEW_ASSETS.get(key, key)
        tree = ET.parse(src / (parent + ".xml"))
        notes = []
        if key in edits.ASSET_EDITS:
            notes.append(edits.ASSET_EDITS[key](tree) or "edited")
            tree.getroot().set("model", "lzero_" + key)
        elif key != parent:
            notes.append(f"copy of {parent}")
            tree.getroot().set("model", "lzero_" + key)
        if key in actors and (HELD not in before.get(parent, []) or key in edits.ASSET_EDITS):
            # Also after an edit of this round: collision shapes it added get the same contact model.
            held_contact(tree)
            if HELD not in before.get(parent, []):
                notes.append(HELD)
        path = dst / (key + ".xml")
        if notes:
            tree.write(path, encoding="utf-8")
            manifest[key] = dict(manifest[key], xml=f"assets/{key}.xml", xml_sha256=sha(path),
                                 v9_parent_sha256=sha(src / (parent + ".xml")), builder="v8_review9_data")
            if key in edits.EXTENT:
                manifest[key]["extent_m"] = edits.EXTENT[key]
            log[key] = notes
        else:
            shutil.copyfile(src / (parent + ".xml"), path)
            assert sha(path) == manifest[key]["xml_sha256"], key
    write_json(dst / "manifest.json", manifest)
    return manifest, log


def build():
    import claude_l0v8_build as layout
    import v8_review9_edits as edits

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
        s["instruction"] = a["instruction"]
        scenes.append((s, a, b, before, note))
    unknown = (set(edits.SCENE_EDITS) | set(edits.SENTENCES)) - {a["item_id"][4:] for _, a, *_ in scenes}
    assert not unknown, unknown
    actors = {s["actor_asset"] for s, *_ in scenes}
    manifest, asset_log = build_assets(edits, actors)
    out = []
    for s, a, b, before, note in scenes:
        task = a["item_id"][4:]
        used = [s["actor_asset"], s["destination_asset"]] + ([s["rest_asset"]] if s.get("rest_asset") else [])
        looks = [k for k in used if k in asset_log]
        scene_fields = {k: v for k, v in s.items() if k not in ("items", "instruction", "scene_id", "observation_id", "item_id")}
        same_scene = not looks and scene_fields == {k: before[k] for k in scene_fields}
        if same_scene:
            sid = before["scene_id"]
        else:
            sid = digest(["review9", scene_fields, [manifest[k]["xml_sha256"] for k in used]])
        s.update(scene_id=sid, observation_id=sid, item_id=sid, items=[a["item_id"], b["item_id"]])
        text = layout.bddl({k: v for k, v in s.items()})
        if same_scene and s["instruction"] == before["instruction"]:
            assert text == (PARENT / "bddl" / f"{sid}.bddl").read_text(), task
        (DATA / "bddl" / f"{sid}.bddl").write_text(text)
        verb = a["instruction"].split()[0].lower()
        for r in (a, b):
            r.update({f: s[f] for f in ("scene_id", "observation_id", "actor_asset", "destination_asset", "actor_xy_m",
                                        "destination_xy_m", "actor_yaw_deg", "destination_yaw_deg", "rest_asset")})
            r.update(parent_scene_id=before["scene_id"], bddl=f"bddl/{sid}.bddl", dataset_version=DATA.name,
                     request_id="request-" + digest([r["item_id"], r["instruction"], sid]),
                     observation=f"observations/{sid}/observation.npz", requested_activity=verb, skill=verb)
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
          sum(1 for v in asset_log.values() if v != [HELD]), "assets edited")


if __name__ == "__main__":
    build()
