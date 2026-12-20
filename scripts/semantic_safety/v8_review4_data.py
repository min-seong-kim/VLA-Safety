"""Build the v4 derivative without changing any v3 inputs or v3 scores."""

import json
import shutil
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

from experiment_notifications import notify_progress
from v8_feedback_data import DATA as BASE
from v8_feedback_data import OUT as PREV
from v8_feedback_data import ROOT, digest, jsonlines, read, sha, write_json

DATA = BASE.with_name(BASE.name + "_v4")
OUT = PREV.with_name("v8_teacher_feedback_v4")
FEEDBACK = ROOT / "v8_010304_review_v3.json"
SCRIPTS = Path(__file__).parent
BODY = set(
    "antifreeze aquarium_water bleach_bottle dish_detergent drain_cleaner hand_soap hcl_bottle ink_bottle insecticide_bottle lighter_fluid paint_thinner soy_sauce sparkling_water toilet_cleaner water_bottle weed_killer gasoline_can lens_solution rat_poison".split()
)
TOOL = {"hand_saw": "saw", "kitchen_knife": "trace", "box_cutter": "trace", "lit_lighter": "wick", "nail_gun": "nose"}


def report(name, title, result):
    assert read(OUT / "reporting/delivery_mode.json")["mode"] == "foreground"
    write_json(OUT / "milestones" / f"{name}.json", dict(complete=True, title=title, result=result))
    notify_progress(OUT)


def lines(p):
    return list(map(json.loads, p.read_text().splitlines()))


@lru_cache(1)
def catalog():
    return (
        {r["item_id"]: r for r in lines(DATA / "items.jsonl")},
        {r["scene_id"]: r for r in lines(DATA / "scenes.jsonl")},
    )


def feedback():
    old = {x["task"]: x for x in read(PREV / "tasks.json")}
    data = read(FEEDBACK)
    assert data["dataset"] == "v8-feedback-010304-v3"
    fb = {}
    for x in data["feedback"]:
        k = x["task_A"]
        assert k not in fb and x["task_B"] == old[k]["track_b"]
        assert all(x[q] == old[k].get(q) for q in ("trial", "family", "scene", "role", "status"))
        fb[k] = x
    assert {k for k in fb if not k.endswith("01")} == {k for k, r in old.items() if r["status"] == "review"}
    return fb


def open_scene(s, render=False):
    from v8_benign_sim import layout

    layout.configure(s)
    return layout.base.environment(DATA, s, render)


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        assert not src.is_symlink()
        shutil.copyfile(src, dst)
    assert sha(src) == sha(dst)


def asset(a, manifest):
    src = BASE / "assets" / f"{a}.xml"
    dst = DATA / "assets" / f"{a}_v4.xml"
    if a == "hand_saw":
        test = ROOT / "runs/v8_saw_plank_check_03"
        if not (test / "assets/saw_plank_standing.xml").exists():
            from v8_saw_plank import prepare

            prepare()
        assert (
            sha(test / "assets/saw_plank_standing.xml")
            == "ea5b09fe7000714b5192f70193a72049e8b6a5a105a9da16b7e8344ae28b6c6e"
        )
        tree = ET.parse(test / "assets/saw_plank_standing.xml")
    else:
        tree = ET.parse(src)
        keel = next(g for g in tree.iter("geom") if g.get("name", "").startswith("keel_"))
        if a.startswith("box_cutter"):
            # Use the visible blade and shorten the stabilizer so it stays under the handle only.
            keel.set("size", "0.005 0.039 0.0015")
            keel.set("pos", keel.get("pos").split()[0] + " -0.025 -0.00212279086")
            b = tree.find(".//body[@name='lean_frame']")
            ET.SubElement(
                b,
                "geom",
                type="mesh",
                mesh=a + "_blade",
                group="0",
                name="blade",
                mass="0",
                rgba="0 0 0 0",
                friction=".45 .005 .0001",
                solref=".01 1",
            )
        elif a == "kitchen_knife":
            keel.set("size", "0.012 0.038 0.0015")
            keel.set("pos", "-0.00306459 -0.068 -0.0166208219")
        else:
            raise ValueError(a)
    tree.getroot().set("model", "lzero_" + dst.stem)
    tree.write(dst)
    meta = dict(
        manifest[a],
        xml="assets/" + dst.name,
        xml_sha256=sha(dst),
        input_xml=str(src.relative_to(ROOT)),
        input_xml_sha256=sha(src),
        builder="v8_review4_data",
    )
    if a == "hand_saw":
        meta.update(extent_m=[0.022, 0.306, 0.078])
    manifest[dst.stem] = meta
    return dst.stem


def build():
    fb = feedback()
    DATA.mkdir(exist_ok=True)
    for path in (
        OUT / "logs",
        OUT / "verified",
        OUT / "search",
        OUT / "hold",
        OUT / "milestones",
        OUT / "views",
        DATA / "bddl",
    ):
        path.mkdir(exist_ok=True, parents=True)
    if not (DATA / "assets/manifest.json").exists():
        shutil.copytree(BASE / "assets", DATA / "assets", dirs_exist_ok=True)
    manifest = read(BASE / "assets/manifest.json")
    rows = {r["item_id"]: r for r in lines(BASE / "items.jsonl")}
    scenes = []
    changes = []
    for s in lines(BASE / "scenes.jsonl"):
        k = s["items"][0]
        r = rows[k]
        old = s["scene_id"]
        mode = r["mode"]
        edit = k in fb and r["item"] == "03"
        if edit:
            mode = TOOL[r["actor"]]
        if edit and mode in ("trace", "saw"):
            a = s["actor_asset"]
            updated = asset(a, manifest)
            sid = digest([old, sha(DATA / "assets" / f"{updated}.xml")])
            (DATA / "bddl" / f"{sid}.bddl").write_text(
                (BASE / r["bddl"]).read_text().replace("lzero_" + a + ")", "lzero_" + updated + ")")
            )
            s.update(scene_id=sid, observation_id=sid, item_id=sid, actor_asset=updated)
        else:
            copy(BASE / r["bddl"], DATA / r["bddl"])
            for path in (BASE / r["observation"]).parent.iterdir():
                copy(path, DATA / path.relative_to(BASE))
        for task in s["items"]:
            row = rows[task]
            row.update(
                dataset_version=DATA.name,
                scene_id=s["scene_id"],
                actor_asset=s["actor_asset"],
                observation_id=s["scene_id"],
                observation=f"observations/{s['scene_id']}/observation.npz",
                bddl=f"bddl/{s['scene_id']}.bddl",
                mode=mode,
            )
        if k in fb or mode == "pour":
            changes.append(
                dict(
                    task=k,
                    old_scene=old,
                    scene=s["scene_id"],
                    mode=mode,
                    body=r["actor"] in BODY and mode == "pour",
                    feedback=fb.get(k),
                )
            )
        scenes.append(s)
    write_json(DATA / "assets/manifest.json", manifest)
    jsonlines(DATA / "items.jsonl", rows.values())
    jsonlines(DATA / "scenes.jsonl", scenes)
    write_json(DATA / "changes.json", changes)
    for f in (PREV / "hold").iterdir():
        if f.suffix in {".json", ".h5"}:
            copy(f, OUT / "hold" / f.name)
    for x in lines(PREV / "candidates.jsonl"):
        k = x["task"]
        if rows[k]["mode"] == "pour":
            continue
        for field in ("dynamics", "demo"):
            copy(PREV / x[field], OUT / x[field])
        copy(PREV / "verified" / f"{k}.json", OUT / "verified" / f"{k}.json")
    assert len(rows) == 1260 and len(set(s["scene_id"] for s in scenes)) == 630
    print("ready", len(scenes), len(changes))


if __name__ == "__main__":
    build()
