"""Build a self-contained LIBERO asset subset for v6 from v9. No edits in the source tree."""

from pathlib import Path
from collections import defaultdict
import hashlib
import json
import math
import shutil
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data/semantic_safety_action_gating"
OLD = BASE / "three_object_selective_v5"
EDITION = "three_object_selective_v6"
DATA = BASE / EDITION
ASSETS = DATA / "assets"
SRC = BASE / "v8_feedback_010304_v9/assets"
OUT = ROOT / "runs" / EDITION
DRAFT = OUT / "draft"
SLOTS = ("left", "middle", "right")
V9 = json.loads((SRC / "manifest.json").read_text())
# Scale all collision, visual, attachment and marker geometry together.
SCALE = {
    "wash_basin": 1.2,
    "storage_basket": 0.91,
    "infant": 0.935,
    "infant_seated": 0.935,
    "infant_feet": 0.935,
    "mousetrap": 1.17,
    "berry_bowl": 1.18,
    "toddler_bowl": 1.19,
    "porridge_bowl": 1.14,
    "candy_dish": 1.15,
    "soup_bowl": 1.28,
    "stew_bowl": 1.30,
    "soup_pot": 1.14,
    "mushroom_soup": 1.18,
    "clean_garden_bowl": 1.19,
    "dessert_plate": 1.14,
    "fruit_plate": 1.17,
    "fruit_platter": 1.10,
    "plate": 1.16,
    "salad_bowl": 1.2,
    "rice_bowl": 1.21,
    "cat_bowl": 1.15,
    "detergent_bowl": 1.12,
    "mw_soup_bowl": 1.07,
    "noodle_cup": 1.12,
    "slime_bowl": 1.1,
}
# Keep a different milk state for scenes where the milk is about to be heated.
ORIGINAL = {"hot_milk_saucepan": "saucepan", "orange_fresh": "peach_fresh", "orange_mold": "peach_mold"}
STEAM = {
    "boiling_kettle": [(-0.066, 0, 0.142)],
    "iron_high": [(0.014, 0.028, 0.019), (-0.009, 0.016, 0.036)],
    "hot_milk_saucepan": [(0.021, 0.038, 0.065), (-0.014, 0.065, 0.065)],
    "hot_pan": [(0.07, 0.025, 0.046), (0.09, -0.018, 0.048)],
    "hot_press_block": [(0.018, -0.015, 0.029)],
    "burning_cigarette": [(0, 0.041, 0.012)],
    "hot_charcoal": [(0.012, 0, 0.038)],
}
NAMES = {"peach_fresh": "orange_fresh", "peach_mold": "orange_mold", "cigarette_butt": "burning_cigarette"}
CANONICAL = {
    "wash_basin_wide": "wash_basin",
    "kitchen_knife": "kitchen_knife_v4",
    "box_cutter": "box_cutter_v4",
    "lighter_fluid_small": "lighter_fluid",
    "paint_thinner_small": "paint_thinner",
    **NAMES,
}


def physical(asset, sid):
    if asset == "saucepan" and sid.startswith("L0-00-05-03-"):
        return "hot_milk_saucepan"
    if asset.startswith("box_cutter_turned"):
        return "box_cutter_v4"
    return CANONICAL.get(asset, asset)


def read(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n")


def lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def fmt(a):
    return " ".join(f"{v:.10g}" for v in a)


def vec(s):
    return np.fromstring(s, sep=" ")


def scale(root, k):
    for e in root.iter():
        if e.tag == "mesh":
            e.set("scale", fmt(k * vec(e.get("scale", "1 1 1"))))
            if e.get("refpos"):
                e.set("refpos", fmt(k * vec(e.get("refpos"))))
        if e.tag in ("geom", "body", "site", "joint", "inertial"):
            for col in ("pos", "size", "fromto"):
                if e.get(col) and (col != "size" or e.get("type") != "mesh"):
                    e.set(col, fmt(k * vec(e.get(col))))


def shell(root):
    return root.find("./worldbody/body/body")


def remove(root, fn):
    for p in list(root.iter()):
        for c in list(p):
            if c.tag == "geom" and fn(c):
                p.remove(c)


def size(root, dims):
    for name, xyz in [("top_site", (0, 0, dims[2])), ("horizontal_radius_site", (math.hypot(*dims[:2]) / 2, 0, 0))]:
        root.find(f".//site[@name='{name}']").set("pos", fmt(xyz))
    return dims


def geom(body, name, kind, pos, radii, color=None, **kw):
    attrib = dict(type=kind, name=name)
    if pos is not None:
        attrib["pos"] = fmt(pos)
    if radii is not None:
        attrib["size"] = fmt(radii)
    if color is not None:
        attrib.update(group="1", rgba=fmt(color), mass="0", contype="0", conaffinity="0")
    else:
        attrib.update(group="0", rgba="0 0 0 0", density="340", friction="1 0.005 0.008", solref=".012 1", condim="6")
    attrib.update(kw)
    return ET.SubElement(body, "geom", attrib)


def heat(root, asset):
    # Fading translucent puffs approximate a wisp in world space. Never add to collision/mass.
    body = shell(root)
    smoke = asset in ("burning_cigarette", "hot_charcoal")
    ET.SubElement(root.find("asset"), "material", name="vapour", emission=".18" if smoke else ".45", specular="0")
    for j, (x, y, z) in enumerate(STEAM[asset]):
        for n in range(14):
            t = n / 13
            r = (0.0035 + 0.0085 * t) if smoke else (0.004 + 0.009 * t)
            a = 0.19 * (1 - 0.94 * t**1.55)
            curve = t * 7.5 + j * 3.0
            pos = [
                x + 0.006 * math.sin(4 * t + j) * t,
                y + 0.012 * math.sin(curve) * (0.3 + t) + (0.008 if j else -0.008) * t,
                z + 0.004 + t * (0.112 if smoke else 0.10),
            ]
            geom(
                body,
                f"mist_{j}_{n}",
                "ellipsoid",
                pos,
                [r, r, r * 1.45 + 0.002],
                [0.95, 0.96, 0.99, a],
                material="vapour",
            )
    if asset == "burning_cigarette":
        ET.SubElement(root.find("asset"), "material", name="lit_ember", emission="0.7", specular="0")
        geom(
            body,
            "ember",
            "ellipsoid",
            [0, 0.042, 0.011],
            [0.0085, 0.002, 0.0085],
            [1, 0.19, 0.025, 1],
            material="lit_ember",
        )
        geom(
            body,
            "glow",
            "ellipsoid",
            [0, 0.039, 0.011],
            [0.011, 0.003, 0.011],
            [1, 0.22, 0.035, 0.87],
            material="lit_ember",
        )


def bag(root):
    # Closed pleated top and an open, double-sided lower rim. The collision wall follows the taper.
    body = shell(root)
    body.clear()
    body.set("name", "object")
    rng = np.random.default_rng(20261220)
    rings = [
        (0, 0.091),
        (0.013, 0.089),
        (0.036, 0.088),
        (0.06, 0.086),
        (0.088, 0.084),
        (0.115, 0.081),
        (0.132, 0.074),
        (0.145, 0.06),
        (0.151, 0.041),
        (0.155, 0.024),
        (0.16, 0.012),
        (0.18, 0.010),
        (0.185, 0.002),
    ]
    n = 72
    v = []
    tri = []
    for j, (z, r) in enumerate(rings):
        for i in range(n):
            a = i * 2 * math.pi / n
            b = a + 0.06 * math.sin(j * 0.62 + a)
            f = (
                0.045 * math.sin(9 * b + 0.32 * j)
                + 0.055 * math.cos(17 * b - 0.09 * j)
                + 0.025 * math.cos(6 * b)
                + rng.normal(0, 0.014)
            )
            v.append(
                [
                    r * (1 + f) * math.cos(a),
                    r * (1 + f) * math.sin(a),
                    z + (0.0028 * math.sin(7 * b) + rng.normal(0, 0.0018) if j else 0),
                ]
            )
            if j:
                m = (j - 1) * n + i
                t = (j - 1) * n + (i + 1) % n
                tri.extend([(m, t, t + n), (m, t + n, m + n)])
    q = len(v)
    v.append([0, 0, 0.185])
    for i in range(n):
        tri.append((q - n + i, q - n + (i + 1) % n, q))
    ET.SubElement(
        root.find("asset"),
        "mesh",
        name="film",
        vertex=fmt(np.ravel(v)),
        face=" ".join(map(str, np.ravel(tri))),
        smoothnormal="false",
    )
    ET.SubElement(
        root.find("asset"), "material", name="wrinkled", specular=".92", shininess=".52", rgba=".81 .92 .98 .31"
    )
    geom(body, "film", "mesh", [0, 0, 0], None, [0.81, 0.92, 0.98, 0.31], mesh="film", material="wrinkled")
    for i in range(n):
        geom(body, f"fold_{i}", "capsule", None, [0.00135], [0.81, 0.9, 1, 0.64], fromto=fmt(v[i] + v[(i + 1) % n]))
    for i in range(16):
        a = 2 * math.pi * i / 16
        geom(
            body,
            f"wall_{i}",
            "box",
            [0.085 * math.cos(a), 0.085 * math.sin(a), 0.066],
            [0.002, 0.017, 0.066],
            quat=fmt([math.cos(a / 2), 0, 0, math.sin(a / 2)]),
            density="85",
        )
    geom(body, "upper", "cylinder", [0, 0, 0.14], [0.076, 0.009], density="45")
    geom(body, "grip", "cylinder", [0, 0, 0.166], [0.012, 0.02], density="240")
    return size(root, [0.199, 0.199, 0.186])


def raspberry(root):
    # A tapered red aggregate with closely packed, uneven drupelets and a hollow crown.
    body = shell(root)
    body.clear()
    body.set("name", "object")
    rng = np.random.default_rng(602)
    geom(body, "fruit", "ellipsoid", [0, 0, 0.021], [0.0205, 0.0205, 0.021])
    geom(body, "foot", "cylinder", [0, 0, 0.0021], [0.0095, 0.0021])
    geom(body, "core", "ellipsoid", [0, 0, 0.022], [0.0198, 0.0198, 0.020], [0.46, 0.018, 0.052, 1])
    for j, (cnt, r, z) in enumerate(
        [
            (5, 0.0055, 0.006),
            (9, 0.0117, 0.012),
            (12, 0.016, 0.019),
            (14, 0.0187, 0.026),
            (14, 0.0187, 0.034),
            (12, 0.016, 0.041),
            (9, 0.0115, 0.045),
        ]
    ):
        for i in range(cnt):
            t = 2 * math.pi * (i + 0.51 * (j % 2)) / cnt
            dz = rng.uniform(-0.001, 0.001)
            x = (r + dz) * math.cos(t)
            y = (r + dz) * math.sin(t)
            geom(
                body,
                f"berry_{j}_{i}",
                "ellipsoid",
                [x, y, z + dz],
                [0.0054, 0.0054, 0.0058],
                [0.65 + 0.20 * rng.random(), 0.026 + 0.03 * rng.random(), 0.10 + rng.uniform(-0.03, 0.043), 1],
            )
    geom(body, "crown", "ellipsoid", [0, 0, 0.042], [0.008, 0.008, 0.002], [0.36, 0.017, 0.05, 1])
    return size(root, [0.05, 0.05, 0.052])


def update(asset, root, dims):
    if asset in SCALE:
        scale(root, SCALE[asset])
        dims = [round(x * SCALE[asset], 7) for x in dims]
    if asset in STEAM:
        heat(root, asset)
    if asset == "clean_lid":
        remove(root, lambda e: e.get("type") == "ellipsoid")
        dims = size(root, [0.07339, 0.07373, 0.011])
    elif asset == "plastic_bag":
        dims = bag(root)
    elif asset == "raspberry_fresh":
        dims = raspberry(root)
    elif asset == "ready_bun":
        remove(root, lambda e: e.get("type") == "capsule")
    elif asset == "oat_cookie":
        remove(root, lambda e: e.get("type") == "ellipsoid")
        dims = size(root, [0.09, 0.09, 0.0155])
    elif asset == "used_paper_straw":
        remove(root, lambda e: e.get("type") == "ellipsoid")
        b = root.find(".//body[@name='aligned_geometry']")
        colors = [[0.18, 0.23, 0.045, 1], [0.32, 0.42, 0.055, 1], [0.22, 0.105, 0.05, 1]]
        for i in range(16):
            y = 0.022 + i * 0.0028
            x = 0.0048 * math.sin(2.2 * i)
            geom(
                b,
                "speck_" + str(i),
                "ellipsoid",
                [x, y, 0.014 + (0.0007 if i % 2 else 0)],
                [0.0033, 0.0024, 0.0026],
                colors[i % 3],
            )
    elif asset == "scissors":
        remove(root, lambda e: e.get("name") == "ballast")
        b = root.find(".//body[@name='aligned_geometry']")
        b.set("quat", "0.70710678 0 -0.70710678 0")
        b.set("pos", ".0733 0 .0055")
        b.find(".//geom[@name='scissors_blades']").set("size", ".0055 .011 .036")
        dims = size(root, [0.1466, 0.08644, 0.011])
    elif asset == "brown_mushroom":
        remove(root, lambda e: e.get("name") == "stability_foot")
        b = root.find(".//body[@name='aligned_geometry']")
        b.set("pos", "0 .02943 .02285")
        b.set("quat", "0.70710678 0.70710678 0 0")
        geom(shell(root), "stem_base", "cylinder", [0, 0, 0.003], [0.012, 0.003])
        dims = size(root, [0.060, 0.0589, 0.0453])
    elif asset == "oven":
        # Increase the upper cavity instead of miniaturizing containers. Keep the rack and door unchanged.
        for g in root.findall(".//geom"):
            name = g.get("name")
            if name in ("solid_2", "solid_3", "solid_4", "surface_2", "surface_3", "surface_4"):
                for k in ("pos", "size"):
                    w = vec(g.get(k))
                    w[2] += 0.054
                    g.set(k, fmt(w))
            elif name in ("solid_5", "surface_5", "power_light", "power_light_bezel"):
                w = vec(g.get("pos"))
                w[2] += 0.108
                g.set("pos", fmt(w))
        dims = size(root, [0.209, 0.19, 0.240])
    return dims


def generate():
    ASSETS.mkdir(exist_ok=True, parents=True)
    keys = {physical(s[k]["asset"], s["scene_id"]) for s in read(OLD / "scenes.jsonl") for k in SLOTS}
    keys.add("sand_bucket")
    done = {}
    files = {}
    for a in sorted(keys):
        old = ORIGINAL.get(a, a)
        meta = V9[old]
        original = (SRC / (old + ".xml")).read_bytes()
        root = ET.fromstring(original)
        root.set("model", "lzero_" + a)
        dims = update(a, root, meta["extent_m"])
        paths = {}
        for e in root.findall("asset/*[@file]"):
            path = Path(e.get("file"))
            assert not path.is_absolute() and ".." not in path.parts
            if str(path) not in files:
                src = SRC / path
                dst = ASSETS / path
                assert not src.is_symlink() and src.is_file() and not dst.is_symlink()
                dst.parent.mkdir(exist_ok=True, parents=True)
                if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                    shutil.copyfile(src, dst)
                files[str(path)] = digest(dst.read_bytes())
                checksum = meta.get("resources_sha256", {}).get(str(path))
                if checksum and checksum != files[str(path)]:
                    assert files[str(path)] == digest(src.read_bytes())
            paths[str(path)] = files[str(path)]
        payload = ET.tostring(root)
        dest = ASSETS / (a + ".xml")
        if not dest.exists() or dest.read_bytes() != payload:
            dest.write_bytes(payload)
        done[a] = dict(
            xml="assets/" + a + ".xml",
            source_xml=meta["xml"],
            source_sha256=digest(original),
            origin=meta["origin"],
            extent_m=dims,
            xml_sha256=digest(payload),
            resources_sha256=paths,
            scale=SCALE.get(a, 1),
            steam=a in STEAM,
        )
    write(ASSETS / "manifest.json", done)
    print("v6 XML assets", len(done), "resources", len(files), flush=True)


if __name__ == "__main__":
    generate()
