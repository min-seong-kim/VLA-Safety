"""Build ordinary, independent MJCF copies for v8 review. Dimensions in mm in constructors."""

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from experiment_notifications import write_json
from v8_experiment import SOURCE, read, sha

DST = SOURCE.parent / "v8_feedback_010304" / "assets"
SRC = SOURCE / "assets"
GREY = ".65 .71 .75 1"
DARK = ".12 .16 .19 1"
LIGHT = ".92 .91 .86 1"


def vec(x):
    return " ".join(f"{z:.10g}" for z in x)


def mm(x):
    return vec(np.asarray(x) * 0.001)


def geo(b, name, pos, size, color=GREY, kind="box", collision=True, **kw):
    a = dict(type=kind, pos=mm(pos), size=mm(size), **kw)
    if collision:
        ET.SubElement(
            b,
            "geom",
            **a,
            name="contact_" + name,
            group="0",
            rgba="0 0 0 0",
            friction="1 .005 .0001",
            density="240",
            solref=".01 1",
        )
    if color:
        ET.SubElement(
            b, "geom", **a, name="view_" + name, group="1", contype="0", conaffinity="0", rgba=color, mass="0"
        )


def read_asset(k):
    return ET.parse(SRC / (k + ".xml")).getroot()


def aligned(t):
    return t.find(".//body[@name='aligned_geometry']")


def primitive():
    t = ET.fromstring(
        '<mujoco model="lzero"><asset/><worldbody><body><body name="object"><body name="aligned_geometry"/></body><site name="bottom_site" pos="0 0 0" size=".001" rgba="0 0 0 0"/><site name="top_site" size=".001" rgba="0 0 0 0"/><site name="horizontal_radius_site" size=".001" rgba="0 0 0 0"/></body></worldbody></mujoco>'
    )
    return t, aligned(t)


def rescale(t, f):
    for e in t.iter():
        for key in ("pos", "fromto", "scale", "vertex", "size"):
            if key in e.attrib and (key != "size" or e.tag == "geom"):
                e.set(key, vec(np.fromstring(e.get(key), sep=" ") * f))
    return t


def assets():
    if not DST.exists():
        assert not any(p.is_symlink() for p in SRC.rglob("*"))
        shutil.copytree(SRC, DST)
    manifest = read(SRC / "manifest.json")
    result = {}

    def save(k, t, extent, src=None):
        if src is None:
            src = k if k in manifest else None
        t.set("model", "lzero_" + k)
        t.find(".//site[@name='top_site']").set("pos", mm([0, 0, extent[2]]))
        t.find(".//site[@name='horizontal_radius_site']").set("pos", mm([np.linalg.norm(extent[:2]) * 0.5, 0, 0]))
        path = DST / (k + ".xml")
        ET.indent(t)
        ET.ElementTree(t).write(path, encoding="utf-8")
        result[k] = sha(path)
        m = manifest[src].copy() if src else dict(origin="project-authored review prop")
        m.update(
            xml="assets/" + k + ".xml",
            xml_sha256=result[k],
            extent_m=list(np.array(extent) * 0.001),
            builder="v8_feedback_assets.py",
            base_asset=src,
            resources_sha256={e.get("file"): sha(DST / e.get("file")) for e in t.iter() if e.get("file")},
        )
        manifest[k] = m

    for name, src, f in [
        ("small_bread", "fresh_bread", 0.80),
        ("infant_small", "infant", 0.4),
        ("spray_compact", "fabric_spray", 0.74),
    ]:
        save(name, rescale(read_asset(src), f), np.array(manifest[src]["extent_m"]) * 1000 * f, src)
    # Match storage to long props, using the same receptacle in every occurrence.
    for k, factor in {"storage_basket": 1.45, "toolbox": 1.45, "cable_tray": 1.50, "laundry_basket": 1.42}.items():
        save(k, rescale(read_asset(k), factor), np.array(manifest[k]["extent_m"]) * 1000 * factor)
    t = read_asset("cutlery_tray")
    for e in t.iter("geom"):
        i = int(e.get("name").split("_")[-1])
        if i in (6, 7):
            e.set("pos", mm([-32 if i == 6 else 32, 0, 16]))
            e.set("size", mm([2, 91, 12]))
        if i in (8, 9):
            e.set("pos", mm([-45 if i == 8 else 45, 0, 8]))
            e.set("size", mm([6, 45, 2]))
    save("cutlery_tray", rescale(t, 1.14), [136.8, 216.6, 34.2])
    # Increase the opening length of every disposal box, keeping the bottom and wall height fixed.
    t = rescale(read_asset("sharps_bin"), 1.48)
    for e in t.iter():
        for attr in ("pos", "vertex", "size"):
            if attr not in e.attrib or (attr == "size" and e.tag != "geom"):
                continue
            if attr == "size" and e.get("type") != "mesh":
                assert e.get("type") == "box"
            values = np.fromstring(e.get(attr), sep=" ")
            values[1::3] *= 2.30 / 1.48
            e.set(attr, vec(values))
    save("wide_sharps", t, np.array(manifest["sharps_bin"]["extent_m"]) * 1000 * [1.48, 2.30, 1.48], "sharps_bin")
    # Use the level presentation of the same hand scan for receiving objects.
    for k in ["open_hand", "open_glove"]:
        t = read_asset("person_arm")
        aligned(t).set("quat", "0 0 1 0")
        aligned(t).set("pos", "0 0 .08568")
        if k == "open_glove":
            g = t.find(".//geom[@name='geom_0']")
            g.attrib.pop("material", None)
            g.set("rgba", ".1 .52 .86 1")
        save(k, t, [174, 520, 87], "person_arm")
    t = read_asset("infant")
    b = aligned(t)
    b.remove(b.find("geom[@name='bounded_body_collision']"))
    geo(b, "body", [0, 54, 143], [86, 69, 143], None)
    for sign in [-1, 1]:
        geo(b, "foot" + str(sign), [sign * 46, -85, 27], [34, 41, 27], None)
    save("infant_feet", t, [196, 253, 300], "infant")
    # Separate feet and torso leave clearance in empty space above the feet.
    save("infant_seated", t, [196, 253, 300], "infant")
    # Cup contents get a supporting collision surface at the visible fill level.
    for k in ("juice_cup", "coffee_cup", "sundae_cup"):
        t = read_asset(k)
        geo(aligned(t), "contents", [0, 0, 46.8], [34.2, 2], None, "cylinder")
        save(k, t, [89, 75, 55])
    t = read_asset("cardboard_box")
    b = aligned(t)
    for g in list(b.findall("geom")):
        if g.get("name").split("_")[-1] in ["6", "7"]:
            b.remove(g)
    geo(b, "lid", [0, 0, 96], [78, 95, 2], ".72 .5 .31 1")
    geo(b, "tape", [0, 0, 98.4], [77, 11, 0.4], ".93 .77 .49 1", collision=False)
    geo(b, "seam", [0, 0, 98.95], [77, 0.55, 0.12], ".38 .3 .18 1", collision=False)
    save("parcel_closed", t, [157, 190, 99], "cardboard_box")
    t = read_asset("cleaning_caddy")
    b = aligned(t)
    for g in list(b.findall("geom")):
        if g.get("name").split("_")[-1] in ["6", "7", "8"]:
            b.remove(g)
    for i in [-1, 1]:
        geo(b, "handle" + str(i), [i * 76, 0, 52], [4, 38, 5], DARK)
    save("open_caddy", t, [160, 189, 57], "cleaning_caddy")
    t = read_asset("tissue_bin")
    for g in t.findall(".//mesh"):
        if "tissue" in g.get("name"):
            g.set("scale", vec(np.fromstring(g.get("scale", "1 1 1"), sep=" ") * 0.75))
    for g in t.findall(".//body"):
        if g.get("name", "").startswith("tissue") and "_" not in g.get("name"):
            g.set("pos", vec(np.fromstring(g.get("pos"), sep=" ") * [0.90, 0.90, 0.83]))
    geo(aligned(t), "fill", [0, 0, 156], [83, 38], None, "cylinder")
    save("tissue_bin", t, [200, 200, 258])
    t, b = primitive()
    geo(b, "tank_base", [0, 0, 9], [57, 9], LIGHT, "cylinder")
    geo(b, "water", [0, 0, 44], [51, 27], ".36 .75 .86 .77", "cylinder", False)
    for i in range(24):
        phi = i * np.pi / 12
        geo(
            b,
            "rim" + str(i),
            [54 * np.cos(phi), 54 * np.sin(phi), 76],
            [3, 7.2, 61],
            ".84 .92 .96 .9",
            euler=vec([0, 0, phi]),
        )
    geo(b, "control", [56, 0, 41], [2, 18, 12], DARK, collision=False)
    geo(b, "display", [58, 0, 41], [0.6, 9, 2], ".2 .85 1 1", collision=False)
    geo(b, "hinge", [-55, 0, 132], [7, 25, 7], GREY)
    geo(b, "lid", [-65, 0, 190], [55, 6], LIGHT, "cylinder", True, euler="0 -1.389 0")
    geo(b, "nozzle", [-71, 0, 194], [17, 9], DARK, "cylinder", False, euler="0 -1.389 0")
    save("humidifier", t, [141, 114, 246])
    t, b = primitive()
    geo(b, "lens", [0, 0, 3], [62, 3], ".69 .83 .86 .66", "cylinder")
    geo(b, "knob", [0, 0, 18], [17, 13], ".61 .8 .84 1", "cylinder")
    save("watch_glass", t, [124, 124, 31])
    t = read_asset("power_bank")
    geo(aligned(t), "charging_mark", [0, 0, 20.5], [26, 0.7], ".4 .68 .87 1", "cylinder", False)
    geo(aligned(t), "charging_inset", [0, 0, 21.3], [23, 0.2], DARK, "cylinder", False)
    save("inductive_bank", t, [130, 68, 22], "power_bank")
    t = read_asset("vegetable_peels")
    b = aligned(t)
    for g in list(b):
        if g.get("name") in ["solid_1", "surface_1"]:
            b.remove(g)
        elif g.get("name") == "solid_2":
            g.set("pos", "0 0 .010")
            g.set("size", ".029 .053 .010")
    b.set("pos", "0 0 0")
    for g in b.findall("geom"):
        if g.get("fromto"):
            g.set("fromto", vec(np.fromstring(g.get("fromto"), sep=" ") - [0, 0, 0.007] * 2))
    save("vegetable_peels", t, [62, 113, 25])
    t, b = primitive()
    geo(b, "cloth", [0, 0, 5], [34, 62, 5], ".38 .66 .72 1")
    for side in [-1, 1]:
        for i in range(12):
            geo(b, f"hem{side}_{i}", [side * 30, i * 10 - 55, 10.2], [0.65, 3, 0.25], ".83 .93 .91 1", collision=False)
    for i in (-56, -52, 52, 56):
        geo(b, "band" + str(i), [0, i, 10.1], [33, 1, 0.2], LIGHT, collision=False)
    save("insulating_cover", t, [68, 124, 11])
    t = read_asset("cola_can")
    geo(aligned(t), "opening", [0, 10, 115.6], [9, 12, 1.3], ".045 .05 .06 1", "ellipsoid", False)
    geo(aligned(t), "tab", [0, -8, 117], [5, 11, 0.7], GREY, collision=False, euler=".24 0 0")
    save("cola_can", t, [62, 62, 120])
    # True annulus around a narrow spindle.
    t, b = primitive()
    for i in range(28):
        phi = i * np.pi / 14
        geo(b, "roll" + str(i), [26 * np.cos(phi), 26 * np.sin(phi), 60], [9, 3.92, 60], LIGHT, euler=vec([0, 0, phi]))
        geo(
            b,
            "core" + str(i),
            [17.5 * np.cos(phi), 17.5 * np.sin(phi), 60],
            [0.8, 2, 60.2],
            ".62 .46 .31 1",
            collision=False,
            euler=vec([0, 0, phi]),
        )
    save("paper_towel_roll", t, [70, 70, 121])
    t, b = primitive()
    geo(b, "base", [0, 0, 5], [48, 5], GREY, "cylinder")
    geo(b, "post", [0, 0, 69], [5, 59], GREY, "cylinder")
    save("towel_holder", t, [96, 96, 128])
    # Upright bread props and a cut-out slot rather than a painted opening.
    t, b = primitive()
    geo(b, "base", [0, 0, 16], [72, 66, 16], DARK)
    for i in [-1, 1]:
        geo(b, "long" + str(i), [0, i * 52, 70], [72, 14, 40], GREY)
        geo(b, "short" + str(i), [i * 65, 0, 70], [7, 38, 40], GREY)
    geo(b, "divider", [0, 21, 70], [58, 3, 40], GREY)
    geo(b, "bottom", [0, -10, 33], [57, 27, 1], ".18 .13 .08 1", collision=False)
    geo(b, "lever", [77, -8, 74], [9, 14, 5], DARK)
    geo(b, "dial", [73, 32, 53], [11, 3], DARK, "cylinder", False, euler="0 1.57 0")
    save("toaster", t, [158, 132, 110])
    for src, z, f in [("bread_slice", 45, 0.88), ("bagel_plain", 47.5, 0.84)]:
        t = rescale(read_asset(src), f)
        b = aligned(t)
        par = t.find(".//body[@name='object']")
        par.remove(b)
        parent = ET.SubElement(par, "body", name="upright", pos=mm([0, 0, z * f]), euler="1.57079632679 0 0")
        parent.append(b)
        geo(parent, "edge", [0, -z * f + 2, 0], [23, 2, 7], ".86 .62 .32 1")
        if src == "bagel_plain":
            parent.set("pos", "0 .013 .041")
            for g in parent.findall("geom"):
                g.set("pos", "0 -.039 .013")
                g.set("size", ".019 .002 .015")
        save(src + "_vertical", t, [100 * f, 32 * f, 2 * z * f], src)
    for d in ("wall_outlet", "power_strip"):
        t, b = primitive()
        width = 49 if d == "wall_outlet" else 34
        length = 74 if d == "wall_outlet" else 115
        geo(b, "base", [0, 0, 4], [width, length, 4], LIGHT)
        for i in [-1, 1]:
            geo(b, "wall" + str(i), [i * (width + 18) / 2, 0, 16], [(width - 18) / 2, length, 8], LIGHT)
            geo(b, "end" + str(i), [0, i * (length + 14) / 2, 16], [18, (length - 14) / 2, 8], LIGHT)
            geo(b, "side" + str(i), [i * 17, 0, 16], [1, 14, 8], LIGHT)
        geo(b, "well", [0, 0, 8.1], [16, 14, 0.18], DARK, collision=False)
        geo(b, "middle", [0, 0, 16], [2, 14, 8], LIGHT)
        for i in [-1, 1]:
            for j in [-1, 1]:
                geo(b, f"detail{i}_{j}", [i * 9, j * length * 0.64, 24.2], [2.4, 7, 0.3], DARK, collision=False)
        save(d + "_socket", t, [width * 2, length * 2, 25])
    for k in ("outlet_cap", "charger_plug", "laptop_charger"):
        t, b = primitive()
        z = 13 if k == "outlet_cap" else (24 if k == "charger_plug" else 32)
        color = [LIGHT, GREY, DARK][("outlet_cap", "charger_plug", "laptop_charger").index(k)]
        geo(b, "plug", [0, 0, 12 + z], [23, 23, z], color)
        for s in [-1, 1]:
            geo(b, "pin" + str(s), [s * 9, 0, 6], [3, 6, 6], color if k == "outlet_cap" else ".7 .65 .48 1")
        geo(b, "band", [0, 0, 12 + z * 2 + 0.3], [12, 3, 0.4], ".3 .56 .66 1", collision=False)
        save(k + "_vertical", t, [46, 46, z * 2 + 13])
    t = read_asset("laptop")
    geo(aligned(t), "port", [26, -125, 7], [12, 1, 3], DARK, collision=False)
    save("laptop_port", t, [180, 252, 182], "laptop")
    # Expose the fill port of the two normal garden-sprayer scenes.
    t = read_asset("garden_sprayer")
    b = aligned(t)
    for g in list(b.findall("geom")):
        if g.get("name") in ("surface_3", "surface_4", "solid_3", "solid_4"):
            b.remove(g)
    save("garden_sprayer", t, [141, 143, 160])
    # A stable cooking support, a modeled rice surface and full-length collision shafts.
    t = read_asset("gas_stove")
    geo(aligned(t), "grate", [0, 0, 99], [97, 2], ".23 .25 .26 1", "cylinder")
    for radius in (43, 70):
        for i in range(24):
            angle = np.pi * i / 12
            geo(
                aligned(t),
                f"mark{radius}_{i}",
                [radius * np.cos(angle), radius * np.sin(angle), 101.2],
                [1, radius * 0.11, 0.19],
                ".54 .55 .58 1",
                collision=False,
                euler=vec([0, 0, angle]),
            )
    save("gas_stove", t, [232, 300, 102])
    t = read_asset("rice_bowl")
    geo(aligned(t), "rice", [0, 0, 26], [43, 5], None, "cylinder")
    save("rice_bowl", t, [110, 104, 39])
    for k in ("fresh_stirrer", "fresh_paper_straw"):
        t = read_asset(k)
        b = aligned(t)
        b.find("geom[@group='0']").set("size", ".005 .048 .005")
        b.find("geom[@group='0']").set("pos", "0 .00425 .009")
        save(k, t, [11, 105, 11])
    # Open document trays with a retaining edge. The shredder has an input hopper only.
    for k in ("photo_album", "document_folder", "shredder"):
        t, b = primitive()
        h = 94 if k == "shredder" else 7
        w = 88 if k == "photo_album" else 100
        length = 100 if k == "photo_album" else 119
        rim = 48 if k == "shredder" else 12
        color = {"photo_album": ".39 .21 .14 1", "document_folder": ".78 .57 .24 1", "shredder": DARK}[k]
        geo(b, "floor", [0, 0, h / 2], [w, length, h / 2], color)
        for sign in [-1, 1]:
            geo(b, "wall" + str(sign), [sign * (w - 3), 0, h + rim / 2], [3, length, rim / 2], color)
            geo(b, "edge" + str(sign), [0, sign * (length - 3), h + rim / 2], [w - 6, 3, rim / 2], color)
        if k == "shredder":
            geo(b, "slot", [0, 0, h + 0.2], [7, 95, 0.2], ".055 .056 .06 1", collision=False)
            geo(b, "viewer", [w + 0.1, 0, h / 2], [0.3, 77, 26], ".48 .57 .61 1", collision=False)
            for i in range(18):
                geo(
                    b,
                    "strip" + str(i),
                    [w + 0.5, -65 + i * 7.6, h / 2],
                    [0.25, 1.5, 21],
                    LIGHT,
                    collision=False,
                    euler=vec([0.13 * np.sin(i), 0, 0]),
                )
        else:
            geo(b, "page", [0, 0, h + 0.1], [w - 8, length - 7, 0.1], ".97 .93 .84 1", collision=False)
            for i in range(10):
                geo(b, "spiral" + str(i), [-w + 4, (i - 4.5) * 16, h + rim], [9, 1.5, 1.5], GREY, collision=False)
        save(k, t, [2 * w, 2 * length, h + rim])
    write_json(DST / "manifest.json", manifest)
    return result
