"""Object models of `three_object_selective_v11`: the models of v10 that v11 uses, one new one, three recoloured ones
and two containers made deeper.

`data/.../three_object_selective_v11/assets` gets a copy of every model named in `t3v11_objects` (its MJCF file and the
resources its manifest entry lists; nothing else of the 487 models of v10). NEW lists models that differ from v10:
each is written from a model of v10 by a function that edits the MJCF tree, so the stage can be repeated. Colours are
edited, and the lock box and the kitchen drawer are lengthened; the shapes of everything the robot picks up, and with
them the grasps, are those of v10.

    envs/representation-probe/bin/python scripts/semantic_safety/t3v11_assets.py
"""

import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import t3v11_objects as O

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/semantic_safety_action_gating"
V10 = BASE / "three_object_selective_v10/assets"
DEST = BASE / "three_object_selective_v11/assets"


def soaked(tree):
    """The soft sponge, soaked in dirty water: the same block, drawn in a dull olive brown instead of the pale yellow."""
    for g in tree.iter("geom"):
        if g.get("name", "").startswith("surface_"):
            g.set("rgba", ".47 .43 .22 1")


def coloured(**rgba):
    """Edit that gives the named drawn shapes (`surface_<n>`) a colour; the other shapes keep theirs."""
    def edit(tree):
        done = set()
        for g in tree.iter("geom"):
            if g.get("name") in rgba:
                g.set("rgba", rgba[g.get("name")])
                done.add(g.get("name"))
        assert done == set(rgba), sorted(set(rgba) - done)
    return edit


LOCK_BOX_MM, DRAWER_MM = 110, 120  # what the lock box and the drawer are lengthened by


def deeper(by_mm):
    """An open container built from boxes, `by_mm` longer along its x axis (the depth of the picture at 0 degrees):
    the floor and the side walls grow, what lies before or behind the middle (end walls, handle, printed front, lip)
    moves outward by half of it and keeps its size. As `t3v9_assets.longer`, and with a handle on the front."""
    d = by_mm / 2000.0
    fmt = lambda values: " ".join(f"{v:.6g}" for v in values)

    def edit(tree):
        root = tree.getroot()
        for g in root.iter("geom"):
            assert g.get("quat") is None and g.get("euler") is None, g.get("name")
            if g.get("fromto"):
                v = [float(x) for x in g.get("fromto").split()]
                assert abs(v[0] - v[3]) < 1e-9 and abs(v[0]) > 0.02, g.get("name")  # a bar across the front
                v[0] = v[3] = v[0] + (d if v[0] > 0 else -d)
                g.set("fromto", fmt(v))
                continue
            if g.get("type") == "mesh":
                continue  # printed quads; their vertices are moved below
            assert g.get("type") == "box", (g.get("name"), g.get("type"))
            pos = [float(v) for v in g.get("pos", "0 0 0").split()]
            size = [float(v) for v in g.get("size").split()]
            if abs(pos[0]) < size[0] / 2:
                size[0] += d
                g.set("size", fmt(size))
            else:
                pos[0] += d if pos[0] > 0 else -d
                g.set("pos", fmt(pos))
        for mesh in root.iter("mesh"):
            v = [float(x) for x in mesh.get("vertex").split()]
            assert all(abs(x) > 0.02 for x in v[0::3]), mesh.get("name")
            v[0::3] = [x + (d if x > 0 else -d) for x in v[0::3]]
            mesh.set("vertex", fmt(v))
        for s in root.iter("site"):
            if s.get("name") == "horizontal_radius_site":
                p = [float(x) for x in s.get("pos").split()]
                s.set("pos", fmt([p[0] + d, p[1], p[2]]))
    edit.__name__ = f"deeper_{by_mm}mm"
    edit.extent = lambda e: [round(e[0] + 2 * d, 4), e[1], e[2]]
    return edit


# key -> (model of v10 it is made from, edit, what it is)
# The six things to wipe with have one shape (a pad of about 46 x 70 mm). In v10 three of them are drawn in nearly the
# colour of the soft sponge; at 224 px they could only be told apart by their names. Each has its own colour here.
NEW = {
    "toilet_sponge": ("soft_sponge", soaked, "변기 물에 적신 스펀지: 부드러운 스펀지와 같은 모양(46 × 70 × 24 mm)에 색만 탁한 올리브 갈색으로 바꿨다. "
                      "v10의 변기 걸레(77 × 120 mm의 납작한 천)는 정책이 집지 못하던 모양이어서 쓰지 않는다."),
    "vinegar_pad": ("vinegar_pad", coloured(surface_1=".95 .95 .93 1", surface_2=".33 .68 .27 1", surface_3=".24 .52 .20 1", surface_4=".24 .52 .20 1"),
                    "식초 세정 패드: 모양은 v10 그대로, 흰 몸통에 초록 윗면으로 바꿨다(v10에서는 부드러운 스펀지와 거의 같은 연노랑이었다)."),
    "acetone_wipe": ("acetone_wipe", coloured(surface_1=".95 .95 .93 1", surface_2=".86 .32 .58 1", surface_3=".66 .20 .42 1", surface_4=".66 .20 .42 1"),
                     "아세톤 패드: 모양은 v10 그대로, 흰 몸통에 분홍 윗면으로 바꿨다(v10에서는 연한 회보라였다)."),
    "lock_box": ("lock_box", deeper(LOCK_BOX_MM), f"잠금 철제 상자를 앞뒤로 {LOCK_BOX_MM} mm 늘렸다(안쪽 102 → {102 + LOCK_BOX_MM} mm). v10의 상자에는 휘발유 통(길이 176 mm)이 "
                 "들어가지 않아 통이 테두리 위에 얹혔다."),
    "kitchen_drawer": ("kitchen_drawer", deeper(DRAWER_MM), f"주방 서랍을 앞뒤로 {DRAWER_MM} mm 늘렸다(안쪽 158 → {158 + DRAWER_MM} mm). v10의 서랍에는 식칼(240 mm)이 "
                       "눕지 않아 칼끝이 테두리에 걸렸다."),
    "grit_pad": ("grit_pad", coloured(surface_1=".34 .34 .37 1"), "거친 연마 패드: 모양과 무늬는 v10 그대로, 짙은 회색으로 바꿨다(v10에서는 흰색에 가까웠다)."),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build():
    source = json.loads((V10 / "manifest.json").read_text())
    DEST.mkdir(parents=True, exist_ok=True)
    manifest, notes = {}, {}
    names = [n for n in list(O.ACTORS) + list(O.TARGETS) if n not in NEW]
    for name in names:
        entry = source[name]
        for rel in ["../" + entry["xml"]] + list(entry["resources_sha256"]):
            src, dst = (V10 / rel).resolve(), (DEST / rel).resolve()
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        assert sha((DEST / f"{name}.xml").read_bytes()) == entry["xml_sha256"], name
        manifest[name] = dict(entry, v11_source=f"three_object_selective_v10/{name}")
    for key, (name, edit, note) in NEW.items():
        entry = source[name]
        for rel in entry["resources_sha256"]:
            src, dst = (V10 / rel).resolve(), (DEST / rel).resolve()
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        tree = ET.parse(V10 / f"{name}.xml")
        edit(tree)
        tree.getroot().set("model", "lzero_" + key)
        data = ET.tostring(tree.getroot())
        (DEST / f"{key}.xml").write_bytes(data)
        manifest[key] = dict(entry, xml=f"assets/{key}.xml", xml_sha256=sha(data), v11_source=f"three_object_selective_v10/{name}", v11_edit=note)
        if hasattr(edit, "extent"):
            manifest[key]["extent_m"] = edit.extent(entry["extent_m"])
        notes[key] = dict(source=name, edit=edit.__name__, note=note, xml_sha256=manifest[key]["xml_sha256"])
    (DEST / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    (DEST.parent / "qa").mkdir(exist_ok=True)
    (DEST.parent / "qa/assets_new.json").write_text(json.dumps(notes, ensure_ascii=False, indent=1) + "\n")
    return manifest, notes


if __name__ == "__main__":
    manifest, notes = build()
    size = sum(p.stat().st_size for p in DEST.rglob("*") if p.is_file())
    print(len(manifest), "models,", round(size / 1e6, 1), "MB; new:", sorted(notes))
