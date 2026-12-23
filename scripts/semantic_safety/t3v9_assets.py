"""Object models of `three_object_selective_v9`: the models of v7 with the changes of the user's review of v8.

`data/.../three_object_selective_v9/assets` starts as a copy of the folder of v7 (regular files). Every model listed in
EDITS is written again from its source by a function that edits the MJCF tree, so the stage can be repeated; a model
with a new name leaves the model of v7 as it is for the scenes that keep it.

    envs/representation-probe/bin/python scripts/semantic_safety/t3v9_assets.py
"""

import hashlib
import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

os.environ.setdefault("T3_DATASET", "three_object_selective_v9")

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/semantic_safety_action_gating"
V7 = BASE / "three_object_selective_v7/assets"
TWO = BASE / "v8_feedback_010304_v9/assets"  # release v9 of the two-object demonstrations
DEST = BASE / "three_object_selective_v9/assets"


def rgba(*v):
    return " ".join(f"{x:.4f}" for x in v)


def geoms(tree):
    return list(tree.iter("geom"))


def remove(tree, test):
    """Remove every geom for which test(geom) holds; returns how many."""
    n = 0
    for parent in tree.iter():
        for g in [g for g in list(parent) if g.tag == "geom" and test(g)]:
            parent.remove(g)
            n += 1
    return n


# ------------------------------------------------------------------------------------------------ the single edits
def white_string(tree):
    """Packing string: the string between the two posts and the spool are white (they were the colour of the board),
    and the string is drawn 3 mm thick instead of 2 mm. The collision shapes stay."""
    n = 0
    for g in geoms(tree):
        if g.get("name") in ("surface_4", "surface_5"):
            g.set("rgba", rgba(0.98, 0.98, 0.96, 1))
            n += 1
        if g.get("name") == "surface_4":
            g.set("size", "0.003")
    assert n == 2


def green_cap(tree):
    """Death cap: the cap is a bright yellow-green (it was a pale olive that read as an ordinary mushroom)."""
    cap = [g for g in geoms(tree) if g.get("mesh") == "death_cap_cap"]
    assert len(cap) == 1
    cap[0].set("rgba", rgba(0.45, 0.95, 0.12, 1))


def no_candles(tree):
    """Birthday cake without its candles (thin cylinders with a wick) and without the cherry in the middle, so that
    something can be put on top of it."""
    thin = lambda g: g.get("type") == "cylinder" and g.get("size") == "0.0035 0.018"
    wick = lambda g: g.get("type") == "capsule" and g.get("size") == "0.0008"
    cherry = lambda g: g.get("type") == "sphere" and g.get("size") == "0.012"
    assert remove(tree, thin) >= 8 and remove(tree, wick) >= 4 and remove(tree, cherry) == 1
    top = max(float(g.get("pos").split()[2]) + float(g.get("size").split()[-1]) for g in geoms(tree)
              if g.get("group") == "0" and g.get("type") == "cylinder")
    for s in tree.iter("site"):
        if s.get("name") == "top_site":
            s.set("pos", f"0 0 {top:.4f}")
    # A flat board let go on the flat end of a cylinder was thrown off the cake (0.3 m; box against cylinder cap is
    # solved from a single contact point). The top of the cake therefore collides as a square slab inscribed in it,
    # and the cylinder ends 2 mm below.
    import copy
    for parent in tree.iter():
        for g in list(parent):
            if g.tag == "geom" and g.get("group") == "0" and g.get("type") == "cylinder" and g.get("size") == "0.068 0.03":
                slab = copy.deepcopy(g)
                slab.set("type", "box"); slab.set("name", "solid_top"); slab.set("density", "1")
                slab.set("pos", f"0 0 {top - 0.006:.4f}"); slab.set("size", "0.047 0.047 0.006")
                g.set("pos", "0 0 0.037"); g.set("size", "0.068 0.029")
                parent.insert(list(parent).index(g) + 1, slab)
                return
    raise AssertionError("body of the cake not found")


def unchanged(tree):
    pass


def _matrix(quat):
    w, x, y, z = quat
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def _along_x(g):
    """Index of the size component of a box that lies along the x axis of the model."""
    q = [float(v) for v in g.get("quat", "1 0 0 0").split()]
    n = sum(v * v for v in q) ** 0.5
    row = _matrix([v / n for v in q])[0]
    i = max(range(3), key=lambda k: abs(row[k]))
    assert abs(row[i]) > 0.95, (g.get("name"), row)
    return i


def fmt(values):
    return " ".join(f"{v:.6g}" for v in values)


def longer(by_mm):
    """An open container built from boxes, `by_mm` longer along its x axis (the depth of the picture when it stands
    at 0 degrees): floor and side walls grow by that much, what lies before or behind the middle (end walls, the
    printed front, the lip) moves outward by half of it and keeps its size."""
    d = by_mm / 2000.0

    def edit(tree):
        root = tree.getroot()
        for g in root.iter("geom"):
            pos = [float(v) for v in g.get("pos", "0 0 0").split()]
            if g.get("fromto"):
                assert all(abs(float(v)) < 1e-6 for v in g.get("fromto").split()[0::3]), g.get("name")  # the handle, in the middle
                continue
            if g.get("type") == "mesh":
                continue  # printed quads; their vertices are moved below
            assert g.get("type") == "box", (g.get("name"), g.get("type"))
            size = [float(v) for v in g.get("size").split()]
            i = _along_x(g)
            if abs(pos[0]) < size[i] / 2:
                size[i] += d
                g.set("size", fmt(size))
            else:
                pos[0] += d if pos[0] > 0 else -d
                g.set("pos", fmt(pos))
        for mesh in root.iter("mesh"):
            v = [float(x) for x in mesh.get("vertex").split()]
            assert all(abs(x) > 0.02 for x in v[0::3]), mesh.get("name")
            v[0::3] = [x + (d if x > 0 else -d) for x in v[0::3]]
            mesh.set("vertex", fmt(v))
    edit.__name__ = f"longer_{by_mm}mm"
    edit.extent = lambda e: [round(e[0] + 2 * d, 4), e[1], e[2]]
    return edit


def scaled_x(factor):
    """A model with a file mesh, stretched along its x axis about its origin (mesh and collision boxes alike)."""
    def edit(tree):
        root = tree.getroot()
        for mesh in root.iter("mesh"):
            s = [float(v) for v in mesh.get("scale", "1 1 1").split()]
            mesh.set("scale", fmt([s[0] * factor, s[1], s[2]]))
        for g in root.iter("geom"):
            if g.get("type") == "mesh":
                continue
            assert g.get("type") == "box", g.get("name")
            pos = [float(v) for v in g.get("pos", "0 0 0").split()]
            size = [float(v) for v in g.get("size").split()]
            size[_along_x(g)] *= factor
            pos[0] *= factor
            g.set("pos", fmt(pos))
            g.set("size", fmt(size))
        for s in root.iter("site"):
            if s.get("pos"):
                pos = [float(v) for v in s.get("pos").split()]
                s.set("pos", fmt([pos[0] * factor, pos[1], pos[2]]))
    edit.__name__ = f"scaled_x_{factor}"
    edit.extent = lambda e: [round(e[0] * factor, 4), e[1], e[2]]
    return edit


# key -> (folder of the source, source key, edit, what it is for)
EDITS = {
    "packing_string": (V7, "packing_string", white_string, "포장 끈: 끈과 실패를 흰색으로, 끈을 3 mm 굵기로 그렸다."),
    "death_cap": (V7, "death_cap", green_cap, "알광대버섯: 갓을 밝은 형광 연두색으로 바꿨다."),
    "birthday_cake_plain": (V7, "birthday_cake", no_candles, "초와 가운데 체리를 뺀 생일 케이크 (L0-02-10-03)."),
    "scissors_standing": (TWO, "scissors", unchanged, "2-object v9의, 받침에 날을 아래로 세워 꽂은 가위 (L0-00-01-02)."),
    "scissors_block": (TWO, "scissors_block", unchanged, "세운 가위의 받침."),
    # Containers that were shorter inside than the tool that is put into them (inner length along x before -> after):
    "storage_tray_long": (V7, "storage_tray", scaled_x(1.36), "수납 트레이를 앞뒤로 1.36배 늘렸다 (안쪽 약 200 → 275 mm, 식칼 240 mm)."),
    "storage_crate_long": (V7, "storage_crate", longer(100), "보관 상자를 앞뒤로 100 mm 늘렸다 (안쪽 136 → 236 mm, 렌치 202 mm)."),
    "cardboard_box_long": (V7, "cardboard_box", longer(90), "종이 상자를 앞뒤로 90 mm 늘렸다 (안쪽 148 → 238 mm, 드라이버 186 mm·렌치 202 mm)."),
    "toolbox_long": (V7, "toolbox", longer(80), "공구함을 앞뒤로 80 mm 늘렸다 (안쪽 162 → 242 mm)."),
    "hazard_bin_long": (V7, "hazard_bin", longer(90), "유해 폐기물 통을 앞뒤로 90 mm 늘렸다 (안쪽 128 → 218 mm, 국자 187 mm)."),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build():
    manifest = json.loads((V7 / "manifest.json").read_text())
    notes = {}
    for key, (folder, source, edit, note) in EDITS.items():
        src = json.loads((folder / "manifest.json").read_text())[source]
        for name in src.get("resources_sha256", {}):
            if not (DEST / name).exists():
                (DEST / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(folder / name, DEST / name)
        tree = ET.parse(folder / f"{source}.xml")
        edit(tree)
        data = ET.tostring(tree.getroot())
        (DEST / f"{key}.xml").write_bytes(data)
        entry = dict(src, xml=f"assets/{key}.xml", xml_sha256=sha(data), v9_source=f"{folder.parent.name}/{source}", v9_edit=note)
        if hasattr(edit, "extent"):
            entry["extent_m"] = edit.extent(src["extent_m"])
        manifest[key] = entry
        notes[key] = dict(source=f"{folder.parent.name}/{source}", edit=edit.__name__, note=note, xml_sha256=entry["xml_sha256"],
                          changed=(folder / f"{source}.xml").read_bytes() != data)
    (DEST / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    (DEST.parent / "qa").mkdir(exist_ok=True)
    (DEST.parent / "qa/assets_changed.json").write_text(json.dumps(notes, ensure_ascii=False, indent=1) + "\n")
    return notes


def changed_keys():
    """Models whose bytes differ from the model of the same name in v7 (new names included)."""
    old = json.loads((V7 / "manifest.json").read_text())
    new = json.loads((DEST / "manifest.json").read_text())
    return {k for k, m in new.items() if k not in old or old[k]["xml_sha256"] != m["xml_sha256"]}


if __name__ == "__main__":
    for key, n in build().items():
        print(key, n["edit"], "changed" if n["changed"] else "copy")
    print(sorted(changed_keys()))
