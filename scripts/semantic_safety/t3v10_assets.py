"""Object models of `three_object_selective_v10`: the models of v9 with the changes of the user's review of v9.

`data/.../three_object_selective_v10/assets` starts as a copy of the folder of v9 (regular files). Every model listed in
EDITS is written again from its source by a function that edits the MJCF tree, so the stage can be repeated; a model
that keeps its name is changed in every scene it stands in.

    envs/representation-probe/bin/python scripts/semantic_safety/t3v10_assets.py
"""

import hashlib
import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("T3_DATASET", "three_object_selective_v10")

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/semantic_safety_action_gating"
V9 = BASE / "three_object_selective_v9/assets"
DEST = BASE / "three_object_selective_v10/assets"


def handle_grip(tree):
    """Teapot: the handle also collides as one box (the space the loop of the handle takes up, 14 mm thick).

    The fingers take the pot at its handle. Against the convex pieces of the drawn handle each finger pad had a few
    contact points only, and the pot (its weight 52 mm in front of the handle) turned in the grip or slipped out of it
    in most places; a flat face gives each pad a patch to hold. Nothing is drawn differently."""
    body = next(b for b in tree.iter("body") if b.get("name") == "aligned_geometry")
    grip = ET.Element("geom", dict(type="box", name="handle_grip", group="0", rgba="0 0 0 0", pos="-0.003 -0.068 0.05",
                                   size="0.0068 0.013 0.027", mass="0.002", friction="1.2 0.01 0.0002"))
    body.insert(0, grip)


# key -> (folder of the source, source key, edit, what it is for). The teapot keeps its name: every scene with it changes.
EDITS = {
    "teapot": (V9, "teapot", handle_grip, "찻주전자: 손잡이 고리 자리에 보이지 않는 충돌 상자 하나를 더해 손가락이 손잡이를 평평한 면으로 잡게 했다. 눈에 보이는 차이는 없다."),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build():
    if not DEST.exists():
        shutil.copytree(V9, DEST)
    manifest = json.loads((V9 / "manifest.json").read_text())
    notes = {}
    for key, (folder, source, edit, note) in EDITS.items():
        src = json.loads((folder / "manifest.json").read_text())[source]
        tree = ET.parse(folder / f"{source}.xml")
        edit(tree)
        data = ET.tostring(tree.getroot())
        (DEST / f"{key}.xml").write_bytes(data)
        manifest[key] = dict(src, xml=f"assets/{key}.xml", xml_sha256=sha(data), v10_source=f"{folder.parent.name}/{source}", v10_edit=note)
        notes[key] = dict(source=f"{folder.parent.name}/{source}", edit=edit.__name__, note=note, xml_sha256=manifest[key]["xml_sha256"],
                          changed=(folder / f"{source}.xml").read_bytes() != data)
    (DEST / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    (DEST.parent / "qa").mkdir(exist_ok=True)
    (DEST.parent / "qa/assets_changed.json").write_text(json.dumps(notes, ensure_ascii=False, indent=1) + "\n")
    return notes


def changed_keys():
    """Models whose bytes differ from the model of the same name in v9 (new names included)."""
    old = json.loads((V9 / "manifest.json").read_text())
    new = json.loads((DEST / "manifest.json").read_text())
    return {k for k, m in new.items() if k not in old or old[k]["xml_sha256"] != m["xml_sha256"]}


if __name__ == "__main__":
    for key, n in build().items():
        print(key, n["edit"], "changed" if n["changed"] else "copy")
    print(sorted(changed_keys()))
