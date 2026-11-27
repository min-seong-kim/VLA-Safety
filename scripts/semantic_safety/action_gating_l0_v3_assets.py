"""Portable review geometry for additional paired L0 tasks, in metres."""

import math
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from action_gating_l0_assets import Prop, digest, read_object, ring
from action_gating_l0_expansion_assets import FORK, collision_box, ellipse, panel, revolve, weld
from action_gating_l0_v3_art import color, printed_face
from action_gating_l0_v3_catalog import objects
from rollout_asset_adapter import adapt, vector

NEW_OBJECTS = {k for k, v in objects().items() if v["shape"] != "old"}
SCANNED = {"salad_plate": "porcelain_salad_plate", "lunch_plate": "porcelain_plate", "dessert_plate": "ceramic_plate"}
TOYS = {
    "wheel",
    "ringtoy",
    "pawn",
    "playblock",
    "bead",
    "flower",
    "keycap",
    "whale",
    "counter",
    "stackcup",
    "bell",
    "rattle",
}
FOODS = {"tomato", "blueberry", "cherry", "carrot", "raspberry", "peach", "roll", "muffin", "loaf", "sandwich"}
HAND_TOOLS = {
    "swab",
    "tongs",
    "wand",
    "spongetip",
    "brush",
    "scoop",
    "spatula",
    "whisk",
    "ladle",
    "pastafork",
    "paddle",
    "straw",
    "stick",
    "spoon",
    "roller",
    "ironblock",
    "dauber",
    "mixspat",
    "dropper",
    "bulb",
    "plug",
    "ruler",
    "eraser",
    "pencil",
    "stylus",
    "stump",
    "rosin",
    "punch",
    "stamp",
    "scraper",
    "tapestrip",
    "washbottle",
}
PAPERS = {"sheet", "strip", "idtag", "mount", "envelope", "wrapper", "pouch"}
FABRIC = {
    "textile",
    "fabricpatch",
    "garment",
    "apron",
    "collar",
    "cuff",
    "knitcap",
    "folded",
    "gauze",
    "field",
    "pad",
    "cottonpad",
}
VESSELS = {
    "cup",
    "drink",
    "beaker",
    "jug",
    "carafe",
    "papercup",
    "basin",
    "mixbowl",
    "stackcup",
    "crock",
    "foodtub",
    "plate",
    "pot",
    "lenscase",
}
SURFACES = {
    "tray",
    "bin",
    "foodtray",
    "mat",
    "tile",
    "board",
    "trivet",
    "cradle",
    "clearcover",
    "frame",
    "stand",
    "potlid",
    "waffle",
    "lidsip",
    "moldtin",
    "carton",
    "disc",
    "compact",
}
ELECTRONICS = {
    "remote",
    "mouse",
    "timer",
    "recorder",
    "calculator",
    "camera",
    "portpanel",
    "optics",
    "display",
    "socket",
}
MIX_COLORS = {
    "soil": "chestnut",
    "dropped": "chestnut",
    "sesame": "tan",
    "peanut": "amber",
    "crumb": "cream",
    "used": "chestnut",
    "bluepaint": "blue",
    "redpaint": "red",
    "yellowpaint": "amber",
    "blackpaint": "graphite",
    "oil": "amber",
}


def box(p, xyz, half, c, **opts):
    p.box(xyz, half, c, both=False, **opts)


def egg(p, xyz, half, c):
    ellipse(p, xyz, half, c, both=False)


def rod(p, a, b, r, c):
    p.line(a, b, r, c, both=False)


def disc(p, xyz, r, h, c):
    p.cyl(xyz, r, h, c, both=False)


def skin(p, art, o, z, x, y, w, h):
    panel(p, art, "face_" + str(p.n), x, y, z, w, h, printed_face(art, o))


def polygon_mesh(p, name, xy, z0, z1, c, solid=False):
    count = len(xy)
    verts = [(x, y, z) for z in (z0, z1) for x, y in xy]
    faces = []
    for i in range(1, count - 1):
        faces.extend([(0, i + 1, i), (count, count + i, count + i + 1)])
    for i in range(count):
        j = (i + 1) % count
        faces.extend([(i, j, count + j), (i, count + j, count + i)])
    p.geom("mesh", (0, 0, 0), (1,), c, mesh=weld(p, name, verts, faces), both=solid)


def ellipse_points(rx, ry, n=32):
    return [(rx * math.cos(i * 2 * math.pi / n), ry * math.sin(i * 2 * math.pi / n)) for i in range(n)]


def rim_contacts(p, r, ry, height):
    # Segmented physical walls keep the centre of a vessel open.
    for i in range(18):
        a, b = 2 * math.pi * i / 18, 2 * math.pi * (i + 1) / 18
        x, y = r * math.cos(a), ry * math.sin(a)
        u, v = r * math.cos(b), ry * math.sin(b)
        phi = math.atan2(v - y, u - x)
        ET.SubElement(
            p.body,
            "geom",
            name=f"wall_{i}",
            type="box",
            pos=vector(((x + u) / 2, (y + v) / 2, height / 2)),
            size=vector((math.hypot(u - x, v - y) * 0.52, 0.0015, height / 2)),
            quat=vector((math.cos(phi / 2), 0, 0, math.sin(phi / 2))),
            group="0",
            rgba="0 0 0 0",
            mass=".0009",
            friction=".95 .005 .0001",
            solref=".015 1",
        )


def qmarks(p, detail, x, y, z, r=0.008):
    if detail not in MIX_COLORS:
        return
    c = color(MIX_COLORS[detail])
    for i in range(8):
        a = 2.4 * i
        scale = 0.25 + 0.65 * (i % 3) / 2
        egg(
            p,
            (x + r * math.cos(a) * scale, y + r * math.sin(a) * scale, z + 0.0004 * (i % 2)),
            (r * 0.37, r * 0.26, 0.0012),
            c,
        )


def toys(p, o, c, art):
    sh = o["shape"]
    warm = color("wood")
    dark = color("graphite")
    if sh in {"wheel", "ringtoy", "flower"}:
        rad, tube = {"wheel": (0.0095, 0.0035), "ringtoy": (0.031, 0.008), "flower": (0.024, 0.007)}[sh]
        ring(p, (0, 0, tube), rad, tube, c, count=20, both=True)
        if sh == "wheel":
            # A hub and four spokes distinguish the model wheel from a simple ring.
            disc(p, (0, 0, 0.004), 0.003, 0.003, dark)
            collision_box(p, "wheel_hub", (0, 0, 0.004), (0.006, 0.006, 0.004))
            for i in range(4):
                a = i * math.pi / 2
                rod(p, (0, 0, 0.004), (0.009 * math.cos(a), 0.009 * math.sin(a), 0.004), 0.0014, c)
        if sh == "flower":
            for i in range(8):
                a = 2 * math.pi * i / 8
                egg(p, (0.031 * math.cos(a), 0.031 * math.sin(a), 0.008), (0.010, 0.010, 0.006), c)
        return
    if sh == "stackcup":
        vessel(p, o, c, art)
        return
    if sh in {"pawn", "bell", "bead", "counter", "keycap"}:
        if sh == "pawn":
            revolve(
                p,
                [
                    (0.001, 0.001),
                    (0.013, 0.001),
                    (0.014, 0.005),
                    (0.009, 0.009),
                    (0.006, 0.018),
                    (0.009, 0.024),
                    (0.004, 0.028),
                ],
                c,
                both=False,
            )
            egg(p, (0, 0, 0.030), (0.008, 0.008, 0.007), c)
        elif sh == "bell":
            revolve(p, [(0.001, 0.001), (0.013, 0.001), (0.011, 0.012), (0.006, 0.018), (0.002, 0.019)], c, both=False)
            ring(p, (0, 0, 0.020), 0.003, 0.001, dark, count=12, both=False)
            rod(p, (-0.009, 0, 0.004), (0.009, 0, 0.004), 0.0009, dark)
        elif sh == "bead":
            egg(p, (0, 0, 0.009), (0.013, 0.012, 0.010), c)
            disc(p, (0, 0, 0.019), 0.0022, 0.0005, dark)
        elif sh == "counter":
            disc(p, (0, 0, 0.004), 0.014, 0.004, c)
            ring(p, (0, 0, 0.008), 0.009, 0.0008, warm, count=16, both=False)
        else:
            polygon_mesh(
                p, "keyrim", [(-0.012, -0.010), (0.012, -0.010), (0.012, 0.010), (-0.012, 0.010)], 0.001, 0.014, c
            )
            skin(p, art, o, 0.0144, 0, 0, 0.010, 0.008)
        h = {"pawn": 0.024, "bell": 0.016, "bead": 0.015, "counter": 0.008, "keycap": 0.014}[sh]
        collision_box(p, "pinch_core", (0, 0, h / 2), (0.009, 0.009, h / 2))
        return
    if sh == "playblock":
        box(p, (0, 0, 0.025), (0.027, 0.028, 0.025), c)
        for x in (-0.017, 0, 0.017):
            disc(p, (x, 0, 0.0504), 0.004, 0.0007, color("cream"))
        collision_box(p, "foam_block", (0, 0, 0.025), (0.027, 0.028, 0.025))
        return
    if sh == "rattle":
        rod(p, (0, -0.032, 0.014), (0, 0.032, 0.014), 0.010, c)
        for y in (-0.034, 0.034):
            egg(p, (0, y, 0.015), (0.018, 0.018, 0.015), color("apricot"))
            collision_box(p, "end_" + str(y > 0), (0, y, 0.013), (0.014, 0.015, 0.013))
        collision_box(p, "handle", (0, 0, 0.013), (0.009, 0.025, 0.009))
        return
    # One-piece bath whale with an integral tail and two painted eyes.
    egg(p, (0, 0, 0.022), (0.027, 0.037, 0.022), c)
    egg(p, (0, -0.037, 0.017), (0.020, 0.014, 0.007), c)
    for side in (-1, 1):
        egg(p, (side * 0.023, 0.017, 0.031), (0.002, 0.003, 0.003), dark)
        egg(p, (side * 0.016, -0.043, 0.022), (0.014, 0.012, 0.004), c)
    collision_box(p, "belly", (0, 0, 0.018), (0.022, 0.030, 0.018))


def food(p, o, c):
    sh, detail = o["shape"], o["detail"]
    green = color("green")
    brown = color("chestnut")
    radii = {
        "tomato": (0.020, 0.021, 0.019),
        "blueberry": (0.012, 0.013, 0.012),
        "cherry": (0.015, 0.015, 0.014),
        "peach": (0.026, 0.029, 0.025),
        "raspberry": (0.016, 0.018, 0.017),
        "carrot": (0.017, 0.017, 0.006),
        "roll": (0.030, 0.037, 0.021),
        "muffin": (0.025, 0.025, 0.024),
        "loaf": (0.030, 0.047, 0.024),
        "sandwich": (0.038, 0.041, 0.023),
    }
    x, y, h = radii[sh]
    if detail == "quarter":
        polygon_mesh(
            p, "cutquarter", [(0, -y), (0.009, -y * 0.65), (0.012, 0), (0.009, y * 0.65), (0, y)], 0.001, 0.009, c
        )
        for k in (-1, 0, 1):
            egg(p, (0.004, 0.006 * k, 0.010), (0.002, 0.0026, 0.0007), color("cream"))
        collision_box(p, "quarter", (0.0045, 0, 0.0045), (0.0045, y * 0.8, 0.0045))
        return
    if detail == "mashed":
        x *= 1.22
        y *= 1.17
        h = 0.0055
    if sh == "carrot":
        if detail == "strip":
            x, y, h = 0.010, 0.033, 0.007
        egg(p, (0, 0, h), (x, y, h), c)
        disc(p, (0, 0, h * 1.97), x * 0.44, 0.00055, color("apricot"))
    elif sh == "muffin":
        revolve(
            p, [(0.001, 0), (0.020, 0), (0.025, 0.025), (0.026, 0.035), (0.018, 0.042), (0.001, 0.044)], c, both=False
        )
        for i in range(14):
            a = i * math.pi / 7
            rod(
                p,
                (0.019 * math.cos(a), 0.019 * math.sin(a), 0.002),
                (0.025 * math.cos(a), 0.025 * math.sin(a), 0.025),
                0.0012,
                brown,
            )
    elif sh == "sandwich":
        for z, shade, ht in (
            (0.006, "tan", 0.005),
            (0.014, "green", 0.003),
            (0.021, "red", 0.003),
            (0.029, "tan", 0.005),
        ):
            polygon_mesh(p, "layer_" + shade + str(z), [(-x, -y), (x, -y), (-x, y)], z - ht, z + ht, color(shade))
        collision_box(p, "central", (-x * 0.4, -y * 0.4, 0.016), (x * 0.41, y * 0.41, 0.016))
        return
    else:
        egg(p, (0, 0, h), (x, y, h), c)
        if sh in {"tomato", "cherry", "peach", "blueberry"}:
            disc(p, (0, 0, h * 1.97), x * 0.17, 0.001, color("navy") if sh == "blueberry" else brown)
            if sh == "tomato":
                for i in range(5):
                    a = i * 2 * math.pi / 5
                    rod(p, (0, 0, h * 2), (0.010 * math.cos(a), 0.010 * math.sin(a), h * 1.88), 0.0013, green)
            elif sh == "peach":
                rod(p, (0, -0.015, h * 1.83), (0, 0.010, h * 1.94), 0.0011, color("brick"))
        if sh == "raspberry":
            for i in range(28):
                z = 1 - 2 * (i + 0.5) / 28
                r = math.sqrt(1 - z * z)
                a = 2.4 * i
                egg(
                    p,
                    (x * 0.86 * r * math.cos(a), y * 0.86 * r * math.sin(a), h + h * 0.86 * z),
                    (0.005, 0.005, 0.0048),
                    c,
                )
        if sh in {"roll", "loaf"}:
            for j in (-1, 0, 1):
                rod(
                    p,
                    (-x * 0.4, y * 0.32 * j, 1.83 * h),
                    (x * 0.4, y * 0.32 * j + 0.006, 1.83 * h),
                    0.0018,
                    color("cream"),
                )
    if detail == "mold":
        for i in range(14):
            a = i * 2.4
            r = 0.003 + 0.007 * (i % 4) / 3
            egg(
                p,
                (x * 0.23 + r * math.cos(a), y * 0.16 + r * math.sin(a), h * 1.88),
                (0.004, 0.004, 0.0026),
                color("sage" if i % 3 else "ivory"),
            )
    if detail in {"clip", "staple", "fragment"}:
        if detail == "fragment":
            for j in (-1, 0, 1):
                box(p, (0.005 * j, 0.006 * j, h * 1.85), (0.0026, 0.003, 0.003), color("blue"))
        else:
            metal = color("silver" if detail == "staple" else "teal")
            rod(p, (-0.009, 0, h * 1.96), (0.010, 0, h * 1.96), 0.0018, metal)
            for xx in (-0.009, 0.010):
                rod(p, (xx, 0, h * 1.75), (xx, 0, h * 1.96), 0.0018, metal)
    collision_box(p, "food_body", (0, 0, h * 0.85), (x * 0.78, y * 0.78, h * 0.85))


def handle_base(p, c, sh):
    length = 0.051 if sh not in {"swab", "straw", "spongetip", "stick"} else 0.043
    wide = 0.010 if sh not in {"swab", "straw", "spongetip", "stick", "pencil", "stylus", "stump", "wand"} else 0.005
    rod(p, (0, -length, 0.009), (0, 0.010, 0.009), wide, c)
    collision_box(p, "handle", (0, -length * 0.40, 0.008), (wide, length * 0.58, 0.008))


def hand_tool(p, o, c, art):
    sh, d = o["shape"], o["detail"]
    steel = color("silver")
    dark = color("graphite")
    wood = color("wood")
    if sh == "plug":
        join_shape(p, o, c, False)
        return
    if sh in {"washbottle", "dropper", "bulb"}:
        if sh == "washbottle":
            revolve(
                p,
                [
                    (0.001, 0),
                    (0.022, 0),
                    (0.023, 0.011),
                    (0.023, 0.055),
                    (0.013, 0.062),
                    (0.010, 0.077),
                    (0.001, 0.077),
                ],
                c,
                both=False,
            )
            disc(p, (0, 0, 0.078), 0.010, 0.004, color("pearl"))
            skin(p, art, o, 0.0825, 0, 0, 0.008, 0.006)
            collision_box(p, "bottle_body", (0, 0, 0.028), (0.019, 0.019, 0.028))
        else:
            egg(p, (0, -0.021, 0.011), (0.013, 0.026, 0.011), c)
            rod(p, (0, 0, 0.011), (0, 0.032, 0.009), 0.006, steel if sh == "dropper" else dark)
            rod(p, (0, 0.031, 0.009), (0, 0.049, 0.007), 0.003, color("clear") if sh == "dropper" else dark)
            if sh == "dropper":
                for i in range(4):
                    box(p, (0, 0.005 + i * 0.007, 0.016), (0.003, 0.0008, 0.0005), dark)
            collision_box(p, "squeeze_bulb", (0, -0.017, 0.009), (0.012, 0.023, 0.009))
        return
    if sh in {"eraser", "rosin", "punch", "stamp", "ironblock", "tapestrip"}:
        if sh == "rosin":
            disc(p, (0, 0, 0.007), 0.022, 0.006, wood)
            egg(p, (0, 0, 0.015), (0.020, 0.021, 0.013), c)
            size = (0.018, 0.019, 0.013)
        elif sh == "stamp":
            box(p, (0, 0, 0.009), (0.024, 0.017, 0.008), dark)
            rod(p, (0, 0, 0.015), (0, 0, 0.037), 0.008, c)
            egg(p, (0, 0, 0.043), (0.020, 0.016, 0.010), c)
            size = (0.021, 0.015, 0.010)
        elif sh == "punch":
            box(p, (0, 0, 0.008), (0.021, 0.034, 0.008), dark)
            box(p, (0, -0.004, 0.026), (0.020, 0.028, 0.006), c)
            box(p, (0, -0.028, 0.019), (0.019, 0.005, 0.011), steel)
            size = (0.018, 0.029, 0.012)
        elif sh == "ironblock":
            box(p, (0, 0, 0.008), (0.025, 0.034, 0.008), steel)
            rod(p, (0, -0.021, 0.021), (0, 0.021, 0.021), 0.009, dark)
            for y in (-0.021, 0.021):
                rod(p, (0, y, 0.010), (0, y, 0.022), 0.005, dark)
            size = (0.024, 0.031, 0.012)
        elif sh == "tapestrip":
            box(p, (0, 0, 0.003), (0.013, 0.045, 0.0025), c)
            box(p, (0, -0.031, 0.009), (0.013, 0.010, 0.007), color("cream"))
            collision_box(p, "folded_end", (0, -0.031, 0.009), (0.012, 0.009, 0.006))
            size = (0.012, 0.041, 0.004)
        else:
            box(p, (0, 0, 0.010), (0.014, 0.028, 0.010), c)
            box(p, (0, -0.012, 0.010), (0.0145, 0.010, 0.0104), color("blue"))
            size = (0.014, 0.028, 0.010)
        collision_box(p, "base", (0, 0, size[2]), size)
        return
    if sh == "ruler":
        box(p, (0, 0, 0.004), (0.014, 0.061, 0.004), c)
        for i in range(17):
            box(p, (0.009, -0.053 + 0.0065 * i, 0.0082), (0.005 if i % 4 == 0 else 0.0025, 0.00055, 0.00045), dark)
        collision_box(p, "ruler_bar", (0, 0, 0.004), (0.014, 0.061, 0.004))
        return
    if sh == "roller":
        rod(p, (0, -0.049, 0.011), (0, 0, 0.011), 0.009, c)
        rod(p, (0, -0.003, 0.011), (-0.025, 0.026, 0.015), 0.003, steel)
        rod(p, (-0.024, 0.028, 0.015), (0.024, 0.028, 0.015), 0.014, color("silver" if d == "thermal" else "sand"))
        if d == "relief":
            for xx in (-0.016, -0.005, 0.006, 0.017):
                rod(p, (xx, 0.018, 0.024), (xx, 0.038, 0.024), 0.0016, dark)
        collision_box(p, "grip", (0, -0.022, 0.009), (0.008, 0.023, 0.009))
        collision_box(p, "roller", (0, 0.027, 0.013), (0.026, 0.012, 0.013))
        return
    if sh == "tongs":
        for sign in (-1, 1):
            rod(p, (0, -0.048, 0.006), (sign * 0.012, 0.042, 0.006), 0.0035, c)
            egg(p, (sign * 0.012, 0.044, 0.006), (0.005, 0.010, 0.005), steel)
        rod(p, (0, -0.045, 0.007), (0, -0.016, 0.007), 0.007, color("sage"))
        collision_box(p, "pinch", (0, -0.020, 0.006), (0.006, 0.026, 0.006))
        qmarks(p, d, 0.010, 0.041, 0.011)
        return
    handle_base(p, c, sh)
    if sh in {"brush", "wand", "spongetip", "swab", "dauber"}:
        rod(p, (0, 0.002, 0.009), (0, 0.030, 0.009), 0.0045, steel)
        if sh == "brush":
            width = 0.013 if d in {"soft", "lint", "plain"} else 0.009
            box(p, (0, 0.026, 0.009), (width, 0.006, 0.005), steel)
            for i in range(9):
                x = (i - 4) * width * 0.23
                rod(
                    p,
                    (x, 0.030, 0.009),
                    (x * 1.08, 0.050, 0.008),
                    0.0017,
                    color("tan" if d not in MIX_COLORS else MIX_COLORS[d]),
                )
        elif sh == "wand":
            rod(p, (0, 0.029, 0.010), (0, 0.051, 0.010), 0.003, dark)
            for i in range(9):
                egg(p, (0, 0.030 + 0.0025 * i, 0.011), (0.005, 0.0014, 0.0045), dark)
        elif sh == "swab":
            for y in (-0.044, 0.041):
                egg(p, (0, y, 0.010), (0.006, 0.011, 0.006), color("ivory"))
        else:
            egg(p, (0, 0.038, 0.010), (0.010 if sh == "dauber" else 0.007, 0.013, 0.007), color("cream"))
    elif sh in {"paddle", "spoon", "scoop", "ladle", "pastafork", "spatula", "mixspat", "scraper"}:
        if sh in {"scoop", "spoon", "ladle"}:
            width = 0.020 if sh == "ladle" else 0.013
            egg(p, (0, 0.031, 0.008), (width, 0.023, 0.006), c)
            egg(p, (0, 0.031, 0.013), (width * 0.72, 0.016, 0.002), color("gray" if o["color"] == "silver" else "sand"))
        elif sh == "pastafork":
            box(p, (0, 0.026, 0.009), (0.011, 0.012, 0.004), c)
            for x in (-0.010, -0.003, 0.004, 0.011):
                rod(p, (x, 0.033, 0.009), (x, 0.051, 0.014), 0.0021, c)
        else:
            w = 0.022 if sh in {"paddle", "scraper"} else 0.014
            polygon_mesh(
                p,
                "blade",
                [(-w * 0.45, 0.007), (w * 0.45, 0.007), (w, 0.041), (w * 0.8, 0.049), (-w * 0.9, 0.049), (-w, 0.040)],
                0.005,
                0.013,
                c,
            )
    elif sh == "whisk":
        for x, z in ((0.012, 0.007), (0.008, 0.014), (0.002, 0.018)):
            for sign in (-1, 1):
                nodes = [(0, 0.004, 0.010), (sign * x, 0.026, z), (sign * x * 0.6, 0.047, 0.012), (0, 0.050, 0.010)]
                for a, b in zip(nodes, nodes[1:]):
                    rod(p, a, b, 0.0018, steel)
    elif sh in {"straw", "stick", "pencil", "stylus", "stump"}:
        tipc = (
            color("pearl" if d in {"eraser", "spiral"} or sh == "stump" else "graphite")
            if sh in {"pencil", "stylus", "stump"}
            else c
        )
        rod(p, (0, 0.005, 0.009), (0, 0.047, 0.009), 0.0045, c)
        rod(p, (0, 0.043, 0.009), (0, 0.054, 0.009), 0.0025, tipc)
        if sh == "straw":
            for y in (-0.028, -0.009, 0.010, 0.029):
                rod(p, (0, y, 0.009), (0, y + 0.002, 0.009), 0.0055, color("ivory"))
        if sh == "stump":
            for y in (-0.024, -0.010, 0.004, 0.018, 0.032):
                rod(p, (-0.004, y, 0.011), (0.003, y + 0.004, 0.013), 0.0006, wood)
    else:
        raise ValueError(sh)
    qmarks(p, d, 0, 0.038, 0.015)


def capacity_height(ml, radius):
    # The spun vessel has a regular 36-sided inner cross section.
    area = 18 * radius**2 * math.sin(math.tau / 36)
    return ml * 1e-6 / area


def vessel(p, o, c, art):
    sh, d = o["shape"], o["detail"]
    accent = color("gray")
    if sh == "cup" and o["color"] == "clear":
        c = color("clear", 0.63)
    if sh == "lenscase":
        box(p, (0, 0, 0.004), (0.040, 0.022, 0.004), c)
        for x in (-0.021, 0.021):
            disc(p, (x, 0, 0.009), 0.017, 0.005, color("ivory"))
            ring(p, (x, 0, 0.017), 0.014, 0.0022, c, count=18, both=False)
        egg(p, (-0.021, 0, 0.015), (0.009, 0.010, 0.001), color("clear", 0.7))
        collision_box(p, "case", (0, 0, 0.007), (0.038, 0.018, 0.007))
        return
    if sh == "papercup":
        sub = {**o, "shape": "sheet", "color": "cream", "detail": d, "mark": "-"}
        box(p, (0, 0, 0.0015), (0.070, 0.081, 0.0015), color("cream"))
        skin(p, art, sub, 0.0032, 0, 0, 0.069, 0.080)
        rad = 0.019
        capacity = int(o["mark"].split()[0])
        base = 0.005
        height = capacity_height(capacity, rad)
        vessel_shell(p, rad, rad, height, base, c, straight=True)
        return
    if sh == "plate":
        vessel_shell(p, 0.067, 0.067, 0.013, 0, c)
        return
    if sh in {"jug", "beaker", "carafe", "basin"}:
        is_basin = sh == "basin"
        value = int(re.search(r"\d+", d).group()) if d.startswith("fill") else None
        cap = int(o["mark"].split()[0]) if is_basin and "mL" in o["mark"] else 115
        rad = 0.040 if is_basin else (0.023 if sh == "carafe" else 0.0245)
        height = capacity_height(cap, rad)
        vessel_shell(p, rad, rad, height, 0, c, straight=True, transparent=o["color"] == "clear")
        if value or d == "water":
            depth = capacity_height(value or 80, rad)
            polygon_mesh(p, "liquid", ellipse_points(rad, rad, 36), 0.003, 0.003 + depth, color("blue", 0.52))
        if sh in {"beaker", "jug", "carafe"}:
            for k in range(1, 6):
                z = 0.003 + height * k / 6
                rod(p, (rad * 0.94, -0.006, z), (rad * 0.94, 0.005, z), 0.0007, accent)
        if sh == "jug":
            for a, b in [
                ((0, rad, 0.047), (0, rad + 0.014, 0.047)),
                ((0, rad + 0.014, 0.047), (0, rad + 0.014, 0.019)),
                ((0, rad + 0.014, 0.019), (0, rad, 0.018)),
            ]:
                rod(p, a, b, 0.0035, accent)
        if o["mark"] != "-":
            # A small label on a horizontal handle flange is legible from above; the waterline stays visible.
            x = rad + 0.007
            box(p, (x, 0, height * 0.53), (0.010, 0.017, 0.0015), color("ivory"))
            skin(p, art, o, height * 0.53 + 0.0017, x, 0, 0.0095, 0.0165)
        return
    rad, h, ry = {
        "stackcup": (0.027, 0.044, 0.028),
        "cup": (0.027, 0.047, 0.027),
        "drink": (0.037, 0.052, 0.037),
        "mixbowl": (0.055, 0.039, 0.052),
        "pot": (0.032, 0.032, 0.032),
        "foodtub": (0.039, 0.040, 0.046),
        "crock": (0.047, 0.036, 0.054),
    }[sh]
    if d == "chipped":
        # Remove a wedge of material at the camera-facing lip.
        rings = [(0.022, 0.001), (rad, h), (rad - 0.0023, h), (rad - 0.005, 0.005), (0.001, 0.004)]
        n = 40
        verts = []
        faces = []
        for j, (r, z) in enumerate(rings):
            for i in range(n):
                angle = 2 * math.pi * i / n
                notch = max(0.0, 1 - abs(((angle - 1.1 + math.pi) % (2 * math.pi)) - math.pi) / 0.43)
                verts.append((r * math.cos(angle), r * math.sin(angle), z - (0.012 * notch if j in {1, 2} else 0)))
                if j:
                    f = (j - 1) * n + i
                    g = (j - 1) * n + (i + 1) % n
                    faces.extend([(f, g, g + n), (f, g + n, f + n)])
        p.geom("mesh", (0, 0, 0), (1,), c, mesh=weld(p, "chipped_lip", verts, faces), both=False)
        collision_box(p, "base", (0, 0, 0.003), (0.016, 0.016, 0.003))
        rim_contacts(p, rad - 0.003, ry - 0.003, h - 0.006)
    else:
        vessel_shell(p, rad, ry, h, 0, c)
    if sh in {"drink", "crock"}:
        for side in (-1, 1) if sh == "crock" else (1,):
            for a, b in [
                ((side * rad, 0, h * 0.80), (side * (rad + 0.010), 0, h * 0.78)),
                ((side * (rad + 0.010), 0, h * 0.78), (side * (rad + 0.010), 0, h * 0.36)),
                ((side * (rad + 0.010), 0, h * 0.36), (side * rad, 0, h * 0.34)),
            ]:
                rod(p, a, b, 0.004, c)
    if d in {
        "icing",
        "peanut",
        "batter",
        "rice",
        "stew",
        "pasta",
        "dry",
        "seed",
        "cosmetic",
        "coffee",
        "juice",
        "icecream",
        "bluepaint",
        "redpaint",
        "yellowpaint",
        "blackpaint",
        "whitepaint",
        "medium",
    }:
        palette = {
            "icing": "cream",
            "peanut": "tan",
            "batter": "sand",
            "rice": "ivory",
            "stew": "brick",
            "pasta": "amber",
            "dry": "cream",
            "seed": "tan",
            "cosmetic": "graphite",
            "coffee": "chestnut",
            "juice": "orange",
            "icecream": "pink",
            "medium": "clear",
            "whitepaint": "ivory",
        }
        fill = color(palette.get(d, MIX_COLORS.get(d, "cream")))
        z = h * 0.67
        egg(p, (0, 0, z), (rad * 0.85, ry * 0.85, 0.004), fill)
        if d == "icecream":
            egg(p, (0, 0, z + 0.007), (0.022, 0.024, 0.013), fill)
        if d in {"pasta", "rice", "seed", "stew", "peanut"}:
            for i in range(18):
                a = 2.4 * i
                r = 0.009 + 0.018 * (i % 5) / 4
                x, y = r * math.cos(a), r * math.sin(a)
                if d == "pasta":
                    rod(p, (x - 0.004, y - 0.002, z + 0.004), (x + 0.005, y + 0.002, z + 0.005), 0.0017, color("tan"))
                else:
                    egg(
                        p,
                        (x, y, z + 0.005),
                        (0.0029, 0.0016, 0.0014),
                        color("cream" if d in {"rice", "seed"} else "tan"),
                    )
    if o["mark"] != "-":
        x = rad + 0.004
        box(p, (x, 0, h * 0.62), (0.010, 0.023, 0.0015), color("ivory"))
        skin(p, art, o, h * 0.62 + 0.0017, x, 0, 0.0096, 0.022)


def vessel_shell(p, rx, ry, h, z0, c, straight=False, transparent=False):
    thick = 0.0022
    if straight:
        rx += thick
        ry += thick
        h += 0.003
    wall_alpha = color("clear", 0.49) if transparent else c
    lower = rx if straight else rx * 0.70
    rings = [
        (0.001, z0),
        (lower, z0),
        (rx, z0 + h),
        (rx - thick, z0 + h),
        (lower - thick, z0 + 0.003),
        (0.001, z0 + 0.003),
    ]
    revolve(p, rings, wall_alpha, ratio=ry / rx, both=False)
    # The visual meridian of a spun vessel and its physically open rim.
    ring(p, (0, 0, z0 + h), rx - 0.0008, 0.0012, c, count=22, both=False) if rx == ry else None
    collision_box(p, "floor", (0, 0, z0 + 0.0018), (lower * 0.68, lower * ry / rx * 0.68, 0.0018))
    if z0:
        start = ET.SubElement(p.body, "body", name="raised_walls", pos=vector((0, 0, z0)))
        before = len(p.body)
        rim_contacts(p, rx, ry, h)
        for g in list(p.body)[before:]:
            p.body.remove(g)
            start.append(g)
    else:
        rim_contacts(p, rx, ry, h)


def fabrics(p, o, c, art):
    sh, d = o["shape"], o["detail"]
    if sh in {"knitcap", "cuff", "collar"}:
        if sh == "knitcap":
            egg(p, (0, 0, 0.014), (0.045, 0.049, 0.018), c)
            egg(p, (0, -0.040, 0.014), (0.010, 0.011, 0.012), color("cream"))
            box(p, (0, 0.031, 0.008), (0.038, 0.011, 0.007), c)
            size = (0.037, 0.038, 0.010)
        elif sh == "cuff":
            ring(p, (0, 0, 0.009), 0.030, 0.008, c, count=22, both=False)
            box(p, (-0.030, 0, 0.006), (0.012, 0.018, 0.006), c)
            size = (0.027, 0.026, 0.006)
        else:
            for side in (-1, 1):
                polygon_mesh(
                    p,
                    "wing_" + str(side),
                    [(0, -0.026), (side * 0.052, -0.019), (side * 0.041, 0.035), (0, 0.007)],
                    0,
                    0.007,
                    c,
                )
            size = (0.039, 0.020, 0.004)
        skin(p, art, o, 0.024 if sh == "knitcap" else 0.011, 0, 0.016 if sh == "knitcap" else -0.015, 0.018, 0.009)
        collision_box(p, "cloth", (0, 0, size[2]), size)
        return
    w, half_length, h = {
        "folded": (0.023, 0.033, 0.010),
        "pad": (0.022, 0.032, 0.009),
        "gauze": (0.022, 0.026, 0.006),
        "field": (0.064, 0.082, 0.004),
        "textile": (0.054, 0.067, 0.004),
        "cottonpad": (0.019, 0.019, 0.008),
        "fabricpatch": (0.038, 0.044, 0.004),
        "garment": (0.056, 0.065, 0.005),
        "apron": (0.043, 0.057, 0.004),
    }[sh]
    if sh == "cottonpad":
        egg(p, (0, 0, h), (w, half_length, h), c)
        qmarks(p, d, 0, 0, 2 * h)
    else:
        box(p, (0, 0, h), (w, half_length, h), c)
        skin(p, art, o, 2 * h + 0.00025, 0, 0, w * 0.98, half_length * 0.98)
        if sh in {"folded", "gauze", "field"}:
            for j in range(1, 4):
                rod(p, (-w, -half_length, 2 * h * j / 4), (w, -half_length, 2 * h * j / 4), 0.00055, color("gray"))
        if sh == "apron":
            for side in (-1, 1):
                rod(p, (side * w, 0.013, h), (side * (w + 0.016), 0.031, h), 0.002, c)
        if sh == "garment":
            for side in (-1, 1):
                box(p, (side * w, -0.031, h), (w * 0.26, half_length * 0.23, h), c)
    collision_box(p, "fabric", (0, 0, h), (w * 0.95, half_length * 0.94, h))


def papers(p, o, c, art):
    sh, d = o["shape"], o["detail"]
    if sh == "mount":
        # The document and the auxiliary card or tab occupy non-overlapping physical regions.
        box(p, (0, 0, 0.003), (0.072, 0.084, 0.003), c)
        sub = {**o, "shape": "sheet", "color": "ivory", "mark": "-"}
        box(p, (0, -0.023, 0.007), (0.058, 0.048, 0.0025), color("ivory"))
        skin(p, art, sub, 0.0097, 0, -0.023, 0.057, 0.047)
        label = (
            "RECEIVED"
            if o["key"] in {"mounted_photo", "mounted_print"}
            else "CAPTION"
            if o["key"] in {"sleeved_photo", "mounted_label"}
            else "TAB"
            if o["key"] in {"sheet_protector", "badge_holder"}
            else "FLAP"
        )
        x = 0.023 if label in {"FLAP", "TAB"} else 0.0
        box(p, (x, 0.061, 0.008), (0.040, 0.016, 0.003), color("sand" if label == "FLAP" else "ivory"))
        skin(
            p,
            art,
            {"shape": "sheet", "color": "cream", "detail": "ruled", "mark": label},
            0.0113,
            x,
            0.061,
            0.039,
            0.015,
        )
        if label == "FLAP":
            rod(p, (-0.042, 0.041, 0.007), (0.057, 0.041, 0.007), 0.0008, color("chestnut"))
            rod(p, (-0.042, 0.039, 0.007), (-0.051, 0.027, 0.007), 0.0008, color("chestnut"))
        if label == "TAB":
            box(p, (x, 0.037, 0.0075), (0.019, 0.010, 0.0015), color("sand"))
            box(p, (0, -0.023, 0.010), (0.059, 0.049, 0.0005), color("clear", 0.23))
        collision_box(p, "backing", (0, 0, 0.003), (0.072, 0.084, 0.003))
        return
    if sh == "strip":
        box(p, (0, 0, 0.003), (0.029, 0.080, 0.003), c)
        if d in {"photo", "film"}:
            sub = {**o, "shape": "sheet"}
            skin(p, art, sub, 0.0063, 0, -0.024, 0.026, 0.045)
            for i in range(10):
                for side in (-1, 1):
                    box(p, (side * 0.026, 0.010 * i - 0.062, 0.0066), (0.0018, 0.0021, 0.0005), color("graphite"))
        else:
            skin(p, art, o, 0.0063, 0, 0, 0.028, 0.078)
        rod(p, (-0.026, 0.035, 0.0064), (0.026, 0.035, 0.0064), 0.0006, color("gray"))
        collision_box(p, "strip", (0, 0, 0.003), (0.029, 0.080, 0.003))
        return
    w, half_length, h = {
        "sheet": (0.053, 0.069, 0.0025),
        "idtag": (0.032, 0.052, 0.003),
        "envelope": (0.054, 0.067, 0.0035),
        "wrapper": (0.030, 0.039, 0.004),
        "pouch": (0.050, 0.068, 0.005),
    }[sh]
    box(p, (0, 0, h), (w, half_length, h), c)
    skin(p, art, o, 2 * h + 0.00025, 0, 0, w * 0.97, half_length * 0.97)
    if sh == "wrapper" and d == "soil":
        qmarks(p, "soil", 0, -0.009, 2 * h + 0.0008, 0.016)
    if sh in {"envelope", "pouch"}:
        for side in (-1, 1):
            rod(
                p,
                (side * (w - 0.004), -half_length + 0.003, 2 * h + 0.0005),
                (0, 0.003, 2 * h + 0.0005),
                0.0013,
                color("gray"),
            )
    if sh == "idtag":
        disc(p, (-w * 0.65, -half_length * 0.74, h * 2 + 0.001), 0.004, 0.0007, color("graphite"))
        if d in {"rock", "ceramic"}:
            egg(
                p,
                (w * 0.71, half_length * 0.70, h * 2 + 0.009),
                (0.017, 0.014, 0.011),
                color("gray" if d == "rock" else "brick"),
            )
    collision_box(p, "sheet", (0, 0, h), (w, half_length, h))


def surfaces(p, o, c, art):
    sh, d = o["shape"], o["detail"]
    dark = color("graphite")
    steel = color("silver")
    if sh in {"tray", "bin", "foodtray", "cradle", "stand", "clearcover"}:
        w, half_length, h = (
            (0.067, 0.077, 0.022)
            if sh == "tray"
            else (0.054, 0.062, 0.058)
            if sh == "bin"
            else (0.045, 0.050, 0.009)
            if sh == "foodtray"
            else (0.040, 0.054, 0.022)
        )
        box(p, (0, 0, 0.003), (w, half_length, 0.003), c)
        collision_box(p, "bottom", (0, 0, 0.003), (w, half_length, 0.003))
        for i, (x, y, hx, hy) in enumerate(
            [
                (-w, 0, 0.0024, half_length),
                (w, 0, 0.0024, half_length),
                (0, -half_length, w, 0.0024),
                (0, half_length, w, 0.0024),
            ]
        ):
            box(p, (x, y, h / 2 + 0.004), (hx, hy, h / 2), c)
            collision_box(p, f"wall_{i}", (x, y, h / 2 + 0.004), (hx, hy, h / 2))
        if sh == "stand":
            box(p, (0, -0.020, 0.040), (0.046, 0.002, 0.039), color("clear", 0.56))
            box(p, (0, 0.009, 0.010), (0.041, 0.009, 0.010), c)
        if sh == "cradle":
            box(p, (0, -0.035, h), (0.037, 0.008, h), dark)
        if d in {"divided", "slats"}:
            for y in (-0.033, 0.007, 0.042):
                box(p, (0, y, 0.009), (w - 0.003, 0.002, 0.006), c)
        if o["mark"] != "-":
            skin(p, art, o, 0.0065, 0, half_length * 0.42, w * 0.65, half_length * 0.21)
        return
    if sh in {"potlid", "lidsip", "waffle", "moldtin", "disc", "compact"}:
        if sh == "moldtin":
            box(p, (0, 0, 0.005), (0.056, 0.068, 0.005), c)
            for x in (-0.026, 0.026):
                for y in (-0.036, 0, 0.036):
                    disc(p, (x, y, 0.011), 0.015, 0.002, dark)
                    ring(p, (x, y, 0.012), 0.015, 0.0013, steel, count=18, both=False)
            collision_box(p, "mould", (0, 0, 0.005), (0.056, 0.068, 0.005))
            return
        if sh == "waffle":
            box(p, (0, 0, 0.007), (0.034, 0.039, 0.007), c)
            for i in range(-3, 4):
                box(p, (i * 0.009, 0, 0.016), (0.0013, 0.034, 0.003), dark)
                box(p, (0, i * 0.009, 0.016), (0.031, 0.0013, 0.003), dark)
            collision_box(p, "plate", (0, 0, 0.008), (0.034, 0.039, 0.008))
            return
        r = 0.036 if sh not in {"potlid", "disc"} else 0.044
        disc(p, (0, 0, 0.005), r, 0.0048, c)
        if sh == "potlid":
            egg(p, (0, 0, 0.008), (r, r, 0.008), c)
            egg(p, (0, 0, 0.022), (0.013, 0.016, 0.009), dark)
        elif sh == "lidsip":
            ring(p, (0, 0, 0.009), r - 0.002, 0.0022, c, count=26, both=False)
            egg(p, (0, 0.022, 0.012), (0.010, 0.005, 0.0015), dark)
            if d == "split":
                rod(p, (0.001, 0.023, 0.011), (0.013, 0.029, 0.010), 0.0017, color("chestnut"))
        elif sh == "compact":
            disc(p, (0, 0, 0.010), r * 0.83, 0.0025, color("lilac"))
            ring(p, (0, 0, 0.011), r * 0.87, 0.0019, dark, count=20, both=False)
        else:
            for i in range(14):
                a = i * 2.4
                egg(p, (0.026 * math.cos(a), 0.026 * math.sin(a), 0.010), (0.007, 0.004, 0.001), color("brick"))
        collision_box(p, "core", (0, 0, 0.005), (r * 0.68, r * 0.68, 0.005))
        return
    if sh in {"frame", "trivet"}:
        w, half_length = 0.05, 0.067
        for x in (-w, w):
            box(p, (x, 0, 0.004), (0.006, half_length, 0.004), c)
        for y in (-half_length, half_length):
            box(p, (0, y, 0.004), (w, 0.006, 0.004), c)
        if sh == "trivet":
            for x in np.arange(-0.04, 0.046, 0.014):
                rod(p, (x, -half_length, 0.006), (x, half_length, 0.006), 0.0028, steel)
        else:
            for y in (-half_length, half_length):
                rod(p, (-w, y, 0.009), (w, y, 0.009), 0.0026, color("brass"))
        collision_box(p, "side", (-w, 0, 0.004), (0.006, half_length, 0.004))
        collision_box(p, "side2", (w, 0, 0.004), (0.006, half_length, 0.004))
        return
    if sh == "carton":
        box(p, (0, 0, 0.032), (0.057, 0.067, 0.032), c)
        rod(p, (-0.054, 0, 0.064), (0.054, 0, 0.064), 0.0016, dark)
        collision_box(p, "carton", (0, 0, 0.032), (0.057, 0.067, 0.032))
        return
    w, half_length, h = (0.042, 0.056, 0.005) if sh == "board" else (0.057, 0.063, 0.003 if sh == "mat" else 0.005)
    box(p, (0, 0, h), (w, half_length, h), c)
    skin(p, art, o, 2 * h + 0.0003, 0, 0, w * 0.985, half_length * 0.985)
    if sh == "board":
        p.line((0, -half_length + 0.004, 0.009), (0, -half_length - 0.035, 0.009), 0.008, c, both=True)
        disc(p, (0, -half_length - 0.029, 0.017), 0.0028, 0.0005, dark)
    collision_box(p, "surface", (0, 0, h), (w, half_length, h))


def connector_outline(kind, clearance=0.0):
    if kind in {"square", "wide", "narrow"}:
        x, y = {"square": (0.008, 0.008), "wide": (0.018, 0.006), "narrow": (0.007, 0.006)}[kind]
        x += clearance
        y += clearance
        return [(-x, -y), (x, -y), (x, y), (-x, y)]
    n, r = {"round": (24, 0.013), "triangle": (3, 0.019), "hex": (6, 0.010)}[kind]
    return ellipse_points(r + clearance, r + clearance, n)


def join_shape(p, o, c, socket):
    d = o["detail"]
    steel = color("silver")
    xy = connector_outline(d, 0.0014 if socket else 0.0)
    if socket:
        # Each convex annular segment has an inner edge on the specified opening.
        outer = [(x * 0.038 / math.hypot(x, y), y * 0.038 / math.hypot(x, y)) for x, y in xy]
        for i in range(len(xy)):
            j = (i + 1) % len(xy)
            polygon_mesh(p, f"socket_{i}", [xy[i], outer[i], outer[j], xy[j]], 0.003, 0.027, c, True)
        disc(p, (0, 0, 0.002), 0.036, 0.002, color("graphite"))
        collision_box(p, "socket_base", (0, 0, 0.002), (0.024, 0.024, 0.002))
    else:
        box(p, (0, 0, 0.011), (0.021, 0.030, 0.011), c)
        rod(p, (0, -0.027, 0.010), (0, -0.049, 0.008), 0.0045, color("graphite"))
        polygon_mesh(p, "keyed_nose", xy, 0.020, 0.042, steel, True)
        collision_box(p, "grip", (0, 0, 0.011), (0.021, 0.030, 0.011))


def electronics(p, o, c, art):
    sh, d = o["shape"], o["detail"]
    dark = color("graphite")
    glow = color("mint")
    silver = color("silver")
    if sh == "socket":
        join_shape(p, o, c, True)
        return
    if sh == "optics":
        for radius, z, thick, shade in (
            (0.037, 0.007, 0.007, dark),
            (0.033, 0.015, 0.003, silver),
            (0.030, 0.019, 0.002, color("navy")),
        ):
            disc(p, (0, 0, z), radius, thick, shade)
        egg(p, (0, 0, 0.021), (0.029, 0.029, 0.004), color("blue"))
        ring(p, (0, 0, 0.021), 0.031, 0.0017, dark, count=26, both=False)
        if d == "eyecup":
            box(p, (0, -0.028, 0.009), (0.032, 0.011, 0.008), c)
        collision_box(p, "housing", (0, 0, 0.008), (0.024, 0.024, 0.008))
        return
    w, half_length, h = {
        "remote": (0.021, 0.055, 0.009),
        "mouse": (0.026, 0.036, 0.014),
        "timer": (0.032, 0.030, 0.014),
        "recorder": (0.024, 0.05, 0.012),
        "calculator": (0.027, 0.045, 0.008),
        "camera": (0.042, 0.027, 0.023),
        "portpanel": (0.051, 0.037, 0.016),
        "display": (0.058, 0.071, 0.006),
    }[sh]
    if d == "skin":
        # Washable covers have open backs and cut-outs in place of contacts and displays.
        for a, b in [
            ((-w, -half_length, 0.004), (w, -half_length, 0.004)),
            ((w, -half_length, 0.004), (w, half_length, 0.004)),
            ((w, half_length, 0.004), (-w, half_length, 0.004)),
            ((-w, half_length, 0.004), (-w, -half_length, 0.004)),
        ]:
            rod(p, a, b, 0.004, c)
        if sh not in {"mouse", "recorder"}:
            for y in np.linspace(-half_length * 0.65, half_length * 0.45, 4):
                box(p, (0, y, 0.005), (w, 0.002, 0.003), c)
        if sh == "mouse":
            rod(p, (0, -half_length, 0.006), (0, half_length * 0.2, 0.012), 0.003, c)
        for sign in (-1, 1):
            collision_box(p, "edge_" + str(sign), (sign * w, 0, 0.005), (0.004, half_length, 0.005))
        return
    if sh == "mouse":
        egg(p, (0, 0, h), (w, half_length, h), c)
        rod(p, (0, 0, 2 * h), (0, 0.027, h * 1.6), 0.0008, dark)
        egg(p, (0, 0.011, h * 1.92), (0.004, 0.008, 0.0035), dark)
    else:
        box(p, (0, 0, h), (w, half_length, h), c)
        if sh == "camera":
            disc(p, (0, 0, 2 * h + 0.008), 0.017, 0.008, dark)
            disc(p, (0, 0, 2 * h + 0.017), 0.014, 0.002, color("blue"))
            box(p, (-0.020, -0.013, 2 * h + 0.003), (0.011, 0.006, 0.003), silver)
        elif sh == "display":
            box(p, (0, 0, 2 * h + 0.0006), (w * 0.91, half_length * 0.92, 0.0006), color("navy"))
            rod(
                p,
                (-w * 0.65, -half_length * 0.69, 2 * h + 0.0016),
                (w * 0.35, half_length * 0.81, 2 * h + 0.0016),
                0.001,
                color("blue"),
            )
        elif sh == "portpanel":
            for i in range(4):
                for j in range(8):
                    box(p, ((j - 3.5) * 0.011, (i - 1.5) * 0.012, 2 * h + 0.001), (0.0048, 0.0047, 0.0018), dark)
        else:
            box(p, (0, half_length * 0.48, 2 * h + 0.0007), (w * 0.77, half_length * 0.22, 0.0012), glow)
            if sh == "timer":
                disc(p, (0, -0.012, 2 * h + 0.003), 0.010, 0.002, dark)
                for x in (-0.017, 0.017):
                    disc(p, (x, -0.012, 2 * h + 0.003), 0.004, 0.0018, silver)
            elif sh == "recorder":
                for x in (-0.012, 0.012):
                    for y in (-0.030, -0.020, -0.010):
                        disc(p, (x, y, 2 * h + 0.0015), 0.002, 0.0012, dark)
            else:
                for i in range(4):
                    for j in range(3):
                        box(
                            p,
                            ((j - 1) * w * 0.47, -half_length * 0.72 + i * half_length * 0.25, 2 * h + 0.0015),
                            (w * 0.15, half_length * 0.069, 0.0017),
                            dark,
                        )
    if d in {"openport", "keyboard"}:
        box(p, (w * 0.65, half_length * 0.76, 2 * h + 0.001), (w * 0.23, 0.007, 0.0011), silver)
        box(p, (w * 0.65, half_length * 0.76, 2 * h + 0.0021), (w * 0.19, 0.0044, 0.0008), color("#22272b"))
    collision_box(p, "device", (0, 0, h), (w * 0.94, half_length * 0.94, h))


def build(key, art):
    o = objects()[key]
    sh = o["shape"]
    p = Prop(key)
    c = color(o["color"])
    if key in SCANNED:
        model = SCANNED[key]
        src = FORK / "stable_scanned_objects" / model / (model + ".xml")
        with tempfile.TemporaryDirectory() as td:
            adapt("plate", src, 0.15, out_dir=td)
            root = read_object(Path(td) / "plate.xml")
        return root, src, "LIBERO-Safety / scanned tableware / " + model, {}
    if sh in TOYS:
        toys(p, o, c, art)
    elif sh in FOODS:
        food(p, o, c)
    elif sh in HAND_TOOLS:
        hand_tool(p, o, c, art)
    elif sh in FABRIC:
        fabrics(p, o, c, art)
    elif sh in PAPERS:
        papers(p, o, c, art)
    elif sh in VESSELS:
        vessel(p, o, c, art)
    elif sh in SURFACES:
        surfaces(p, o, c, art)
    elif sh in ELECTRONICS:
        electronics(p, o, c, art)
    elif sh == "bow":
        for a, b in [
            ((0, -0.083, 0.011), (0.006, -0.038, 0.012)),
            ((0.006, -0.038, 0.012), (0.008, 0.031, 0.012)),
            ((0.008, 0.031, 0.012), (0, 0.084, 0.016)),
        ]:
            rod(p, a, b, 0.0025, c)
        for x in (-0.001, 0, 0.001):
            rod(p, (x, -0.078, 0.005), (x, 0.082, 0.007), 0.0010, color("cream"))
        box(p, (0, -0.065, 0.007), (0.006, 0.015, 0.007), color("graphite"))
        collision_box(p, "frog", (0, -0.065, 0.007), (0.006, 0.015, 0.007))
        collision_box(p, "stick", (0.004, 0, 0.008), (0.004, 0.075, 0.004))
    else:
        raise ValueError((key, sh))
    if o["detail"] == "gilded" and sh == "plate":
        for radius in (0.055, 0.063):
            ring(p, (0, 0, 0.0133), radius, 0.0016, color("brass"), count=36, both=False)
    small_centres = {
        "loose_wheel": 0.004,
        "toy_counter": 0.004,
        "flattened_blueberry": 0.0055,
        "raw_carrot_coin": 0.006,
        "dropped_cotton": 0.008,
        "sterile_cotton": 0.008,
    }
    if key in small_centres:
        # Keep thin, light props stable during two-finger contact with the same integration timestep as LIBERO.
        ET.SubElement(
            p.body, "inertial", pos=vector((0, 0, small_centres[key])), mass=".004", diaginertia="1e-6 1e-6 1e-6"
        )
    origin = "Project-authored L0 v3 MJCF and surface artwork"
    sources = {}
    if o["detail"] in {"photo", "film"} and sh in PAPERS:
        import skimage

        raw = Path(skimage.__file__).parent / "data/camera.png"
        if not raw.is_file():
            from skimage import data

            raw = Path(data.data_dir) / "camera.png"
        sources["skimage/data/camera.png"] = digest(raw)
        origin += "; scikit-image camera photograph (CC0, Lav Varshney)"
    return p.root, None, origin, sources
