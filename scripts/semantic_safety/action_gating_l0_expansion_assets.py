"""Portable meshes and visual variants for the directly observable L0 scenarios."""

from hashlib import sha256
import math
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from action_gating_l0_assets import (
    LIBERO_ASSETS,
    V6,
    ROOT,
    Prop,
    DARK,
    WHITE,
    STEEL,
    CREAM,
    custom,
    read_object,
    ring,
    vector,
)
from rollout_asset_adapter import adapt, bounds

FORK = ROOT / "data/safety_sources/sources/libero_safety_code/libero/libero/assets"
HA = ROOT / "data/safety_sources/raw/hazardarena_selected/HazardArena/assets/obj/meshes"
ARM = ".16 .29 .32 1"
PAPER = ".93 .89 .79 1"
SOIL = ".23 .14 .082 1"
CORAL = ".82 .36 .24 1"
BONE = ".86 .79 .60 1"

DOCUMENTS = {
    "original_letter",
    "original_map",
    "work_map",
    "photo_original",
    "photo_envelope",
    "art_print",
    "card_stock",
    "certificate",
    "tab_divider",
    "film_negative",
    "film_leader",
    "pastel",
    "lamination_card",
    "watercolor_original",
    "blend_card",
    "archive_folder",
    "inkjet_print",
    "laminated_menu",
}
FABRICS = {"nylon_swatch", "cotton_swatch", "navy_textile", "white_textile"}
PADS = {
    "grit_pad",
    "lens_cloth",
    "vinegar_pad",
    "neutral_pad",
    "acetone_wipe",
    "soap_wipe",
    "soil_wiper",
    "kitchen_wiper",
    "soft_sponge",
}
MATS = {"vinyl_mat", "vanity_vinyl", "desk_mat", "prep_mat", "heat_rest", "trivet"}
BINS = {
    "sewing_box",
    "candy_jar",
    "cup_holder",
    "reject_bin",
    "reject_utensils",
    "kitchen_drawer",
    "laundry_tub",
    "book_rack",
}
BOWLS = {
    "toddler_bowl",
    "berry_bowl",
    "colander",
    "soup_bowl",
    "salad_bowl",
    "wash_basin",
    "muddy_bowl",
    "clean_garden_bowl",
    "scale_bowl",
}
NATIVE = {
    "keyboard": (FORK / "stable_scanned_objects/keyboard/keyboard.xml", 0.148),
    "moka_pot": (LIBERO_ASSETS / "turbosquid_objects/moka_pot/moka_pot.xml", 0.115),
    "ramekin": (
        LIBERO_ASSETS / "stable_scanned_objects/glazed_rim_porcelain_ramekin/glazed_rim_porcelain_ramekin.xml",
        0.065,
    ),
    "drink_mug": (LIBERO_ASSETS / "turbosquid_objects/red_coffee_mug/red_coffee_mug.xml", 0.113),
    "styler_hot": (HA / "tools/curling_iron/curling_iron_1/curling_iron.xml", 0.172),
    "styler_cool": (HA / "tools/curling_iron/curling_iron_1/curling_iron.xml", 0.172),
}
V6_ALIASES = {
    "bagel_fragment": "bread",
    "bagel_plain": "bread",
    "soil_spoon": "spoon",
    "clean_spoon": "spoon",
    "scissors": "scissors",
    "paper_book": "book",
}
PROJECT_ASSETS = (
    DOCUMENTS
    | FABRICS
    | PADS
    | MATS
    | BINS
    | BOWLS
    | set(NATIVE)
    | set(V6_ALIASES)
    | {
        "rubber_duck",
        "button",
        "grape_whole",
        "grape_quarter",
        "banana_strip",
        "hard_candy",
        "berry_fresh",
        "berry_mold",
        "cream_mold",
        "cream_plain",
        "soil_tongs",
        "clean_tongs",
        "washed_apple",
        "soil_plug",
        "foam_cup",
        "oven",
        "oven_mitt",
        "dish_hot",
        "dish_cool",
        "iron_high",
        "iron_low",
        "bath_book",
        "key_cover",
        "kitchen_scale",
        "optical_disc",
        "bleach_pen",
        "color_pen",
        "marble_tile",
        "plain_glass",
        "acrylic_sign",
        "glass_palette",
        "wet_brush",
        "window_mat",
        "tape_strip",
        "interleaf",
        "carton",
        "ruler",
        "ink_stamp",
        "bone_folder",
        "support_board",
        "paper_punch",
        "steel_scrubber",
        "rust_plate",
        "glasses",
        "cast_iron",
        "wire_brush",
        "record_brush",
        "record",
        "loupe",
        "adhesive_film",
        "wood_spoon_split",
        "wood_spoon_clean",
    }
)


def ellipse(p, xyz, radii, color, **kw):
    p.geom("ellipsoid", xyz, radii, color, **kw)


def weld(p, key, vertices, faces, uv=None):
    attrs = dict(name=key, vertex=vector(np.array(vertices).ravel()), face=" ".join(str(j) for f in faces for j in f))
    if uv is not None:
        attrs["texcoord"] = vector(np.array(uv).ravel())
    ET.SubElement(p.asset, "mesh", **attrs)
    return key


def revolve(p, rings, color, ratio=1.0, label="shell", segments=36, **kw):
    v = []
    faces = []
    for r, z in rings:
        for i in range(segments):
            a = 2 * math.pi * i / segments
            v.append((max(r, 0.00015) * math.cos(a), ratio * max(r, 0.00015) * math.sin(a), z))
    for j in range(len(rings) - 1):
        for i in range(segments):
            a = j * segments + i
            b = j * segments + (i + 1) % segments
            faces.extend([(a, b, b + segments), (a, b + segments, a + segments)])
    p.geom("mesh", (0, 0, 0), (1,), color, mesh=weld(p, label, v, faces), **kw)


def panel(p, art, name, x, y, z, half_x, half_y, texture):
    # A very thin rectangular mesh explicitly maps the complete UV image to the upper face.
    tex_name = name + "_ink"
    p.material(tex_name, art / (texture + ".png"))
    verts = [(-half_x, -half_y, 0), (half_x, -half_y, 0), (half_x, half_y, 0), (-half_x, half_y, 0), (0, 0, -0.00065)]
    faces = [(0, 1, 2), (0, 2, 3), (0, 4, 1), (1, 4, 2), (2, 4, 3), (3, 4, 0)]
    mesh = weld(p, name, verts, faces, [(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5)])
    p.geom("mesh", (x, y, z), (1,), WHITE, mesh=mesh, material=tex_name, both=False)


def clip(p, x, y, z, along=0.018):
    # A physical wide-handling tab for otherwise flat samples, outside the working surface.
    p.box((x, y, z + 0.004), (along, 0.006, 0.004), ".36 .39 .39 1")
    p.line((x - along * 0.66, y, z + 0.006), (x - along * 0.55, y, z + 0.019), 0.0018, STEEL)
    p.line((x + along * 0.66, y, z + 0.006), (x + along * 0.55, y, z + 0.019), 0.0018, STEEL)
    p.line((x - along * 0.55, y, z + 0.019), (x + along * 0.55, y, z + 0.019), 0.0018, STEEL)


def label_font(size):
    return ImageFont.truetype("DejaVuSans.ttf", size)


def artwork(art):
    from skimage import data

    rng = np.random.default_rng(72146)
    original = ImageOps.fit(Image.fromarray(data.camera()).convert("RGB"), (184, 220))
    w, h = 256, 336
    for name in sorted(
        DOCUMENTS
        | FABRICS
        | {"bath_cover", "scale_display", "dial_low", "dial_high", "iron_label", "rust", "sponge", "vinyl_art"}
    ):
        image = Image.new("RGB", (w, h), "#efe6cf")
        d = ImageDraw.Draw(image)
        if name in {"original_map", "work_map"}:
            d.rectangle((0, 0, w, h), fill="#dce0c9")
            for y in range(-10, 345, 27):
                pts = [(x, y + 10 * math.sin(x * 0.02 + y * 0.01)) for x in range(-1, w + 8, 7)]
                d.line(pts, fill="#b3bf92", width=3)
            d.line(
                [(15, 345), (50, 255), (81, 234), (62, 164), (132, 116), (162, 81), (140, -8)], fill="#81bac2", width=14
            )
            d.line([(14, 278), (84, 249), (124, 204), (115, 150), (179, 121), (232, 64)], fill="#ae654a", width=5)
            d.text((14, 13), "FIELD ATLAS", font=label_font(19), fill="#344343")
            if name == "work_map":
                d.text((108, 300), "FIELD COPY", font=label_font(15), fill="#2d4349")
                for y in range(0, h, 15):
                    d.line((209, y, 209, y + 7), fill="#45474a", width=2)
        elif name in {
            "photo_original",
            "film_negative",
            "film_leader",
            "inkjet_print",
            "lamination_card",
            "laminated_menu",
            "art_print",
            "pastel",
            "watercolor_original",
            "blend_card",
        }:
            if name.startswith("film"):
                image = Image.new("RGB", (w, h), "#655047")
                d = ImageDraw.Draw(image)
                for yy in (16, 108, 199):
                    if name == "film_negative":
                        frame = ImageOps.invert(original.resize((173, 84)))
                        image.paste(ImageOps.colorize(ImageOps.grayscale(frame), "#4c3026", "#d8b38e"), (41, yy))
                    else:
                        d.rectangle((40, yy, 215, yy + 84), fill="#4b4038")
                for yy in range(10, h, 20):
                    for xx in (12, 230):
                        d.rounded_rectangle((xx, yy, xx + 13, yy + 9), radius=2, fill="#e6dcc7")
            elif name in {"photo_original", "inkjet_print"}:
                image.paste(original, (36, 43))
                d.rectangle((35, 42, 220, 264), outline="#484943")
            elif name in {"lamination_card", "laminated_menu"}:
                d.rectangle((12, 15, 244, 321), outline="#658280", width=6)
                d.text((40, 30), "MENU" if name == "laminated_menu" else "GARDEN", font=label_font(32), fill="#35474b")
                for i in range(4):
                    y = 112 + 42 * i
                    d.ellipse((40, y, 56, y + 16), fill="#a6694a")
                    d.line((71, y + 6, 201, y + 6), fill="#78908a", width=4)
            elif name == "blend_card":
                for j, col in enumerate(["#d27265", "#d7ab60", "#779391", "#6b839e"]):
                    d.rounded_rectangle((28, 27 + 73 * j, 226, 66 + 73 * j), 8, fill=col)
            else:
                d.rectangle((12, 14, 244, 321), outline="#cfbca7", width=2)
                d.ellipse((163, 53, 198, 88), fill="#e7ad72")
                for j, co in enumerate(["#a5c9c0", "#79a6ab", "#577d88", "#496a76"]):
                    coords = [(x, int(151 + j * 25 + 21 * math.sin(x * 0.018 + j * 0.82))) for x in range(24, 234, 4)]
                    d.polygon(coords + [(232, 291), (24, 291)], fill=co)
                if name == "art_print":
                    d.rectangle((24, 31, 232, 291), fill="#e1d9c2")
                    for i in range(5):
                        x = 36 + i * 39
                        d.rectangle((x, 99, x + 8, 257), fill="#434b4c")
                        d.arc((x - 1, 64, x + 46, 139), 179, 357, fill="#434b4c", width=7)
                    for x in range(32, 230, 6):
                        d.line((x, 242, x + 7, 278), fill="#535955", width=2)
                if name == "pastel":
                    d.rectangle((24, 31, 232, 291), fill="#a48e96")
                    d.rectangle((24, 201, 232, 291), fill="#c0a68c")
                    for x, y, co in ((71, 209, "#b16e53"), (132, 181, "#ad8050"), (165, 229, "#87916e")):
                        d.ellipse((x - 33, y - 32, x + 33, y + 32), fill=co)
                        d.line((x, y - 27, x + 3, y - 40), fill="#545044", width=3)
                    for i in range(1200):
                        x, y = rng.integers([25, 150], [231, 288])
                        d.line((int(x), int(y), int(x) + 2, int(y) - 1), fill="#98aaa1")
        elif name in {
            "original_letter",
            "certificate",
            "card_stock",
            "tab_divider",
            "photo_envelope",
            "archive_folder",
        }:
            if name in {"photo_envelope", "archive_folder"}:
                d.rectangle((0, 0, w, h), fill="#cab898" if name == "photo_envelope" else "#d3bc88")
                d.line([(0, 38), (128, 157), (256, 38)], fill="#9a846b", width=3)
                d.rounded_rectangle((64, 202, 193, 251), 4, fill="#eee3cb")
            elif name == "certificate":
                for j in (9, 16, 24):
                    d.rectangle((j, j, w - j, h - j), outline="#9a8362", width=2)
                d.text((33, 86), "CERTIFICATE", font=label_font(26), fill="#363c47")
                for j in range(4):
                    d.line((40, 144 + j * 15, 212, 144 + j * 15), fill="#888781", width=2)
                d.ellipse((42, 225, 81, 264), fill="#b29b4f")
                d.line(
                    [(105, 240), (121, 226), (126, 245), (144, 233), (159, 239), (175, 235)], fill="#395675", width=3
                )
            elif name == "original_letter":
                for j in range(12):
                    for k in range(6):
                        x = 24 + k * 34
                        y = 52 + j * 18
                        d.line(
                            [
                                (x, y + 2),
                                (x + 5, y - 3),
                                (x + 9, y + 1),
                                (x + 14, y - 2),
                                (x + 19, y + 1),
                                (x + 26, y - 1),
                            ],
                            fill="#595750",
                            width=2,
                        )
            elif name == "card_stock":
                d.rectangle((4, 4, 251, 331), fill="#cccfac")
                d.line((128, 3, 128, 332), fill="#8d9578", width=3)
                d.text((22, 44), "THANK YOU", font=label_font(19), fill="#58615b")
            else:
                for y in range(45, h, 19):
                    d.line((26, y, 234, y), fill="#c2c9c4", width=2)
        elif name in FABRICS:
            cloth = {
                "nylon_swatch": "#a89a9c",
                "cotton_swatch": "#b8b5a3",
                "navy_textile": "#324961",
                "white_textile": "#d8d7ce",
            }[name]
            d.rectangle((0, 0, w, h), fill=cloth)
            for j in range(5, h, 9):
                d.line(
                    (2, j, w - 1, j + 2),
                    fill=Image.new("RGB", (1, 1), cloth).point(lambda k: min(k + 10, 255)).getpixel((0, 0)),
                )
            d.rectangle((134, 191, 241, 312), fill="#e9e4d8", outline="#7d7c72", width=2)
            if name in {"navy_textile", "white_textile"}:
                d.polygon([(150, 286), (189, 210), (227, 286)], outline="#303638", width=5)
                if name == "navy_textile":
                    d.line((148, 217, 230, 292), fill="#24282a", width=6)
                    d.line((229, 218, 150, 290), fill="#24282a", width=6)
            else:
                d.polygon([(147, 279), (167, 245), (214, 245), (224, 279)], outline="#303638", width=5)
                dots = 1 if name == "nylon_swatch" else 3
                for k in range(dots):
                    d.ellipse((175 + 9 * k, 258, 180 + 9 * k, 263), fill="#24272a")
        elif name == "bath_cover":
            d.rectangle((0, 0, w, h), fill="#73b9c2")
            d.ellipse((33, 121, 171, 213), fill="#ecbc51")
            d.ellipse((107, 77, 162, 144), fill="#ecbc51")
            d.ellipse((139, 95, 146, 101), fill="#262c31")
            d.polygon([(160, 103), (193, 112), (159, 121)], fill="#c8754a")
            for j in range(4):
                d.arc((13 + j * 62, 199, 78 + j * 62, 245), 0, 180, fill="#e5efdd", width=6)
        elif name == "scale_display":
            d.rectangle((0, 0, w, h), fill="#a3b7ad")
            d.text((78, 106), "0", font=label_font(109), fill="#2e3f3f")
            d.text((153, 189), "g", font=label_font(28), fill="#2e3f3f")
        elif name.startswith("dial"):
            d.ellipse((17, 43, 238, 263), fill="#dfded6", outline="#555c58", width=8)
            for a in np.linspace(-2.45, 2.45, 9):
                x = 128 + 91 * math.sin(a)
                y = 152 - 91 * math.cos(a)
                d.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#4b5553")
            a = -1.4 if name.endswith("low") else 1.4
            d.line((128, 152, 128 + 77 * math.sin(a), 152 - 77 * math.cos(a)), fill="#943e30", width=10)
        elif name == "rust":
            ar = rng.normal(0, 13, (h, w, 1)) + np.array([123, 99, 78])
            image = Image.fromarray(ar.clip(0, 255).astype("uint8"))
            d = ImageDraw.Draw(image)
            for i in range(230):
                x, y = rng.integers([0, 0], [w, h])
                r = int(rng.integers(1, 7))
                d.ellipse((x - r, y - r, x + r, y + r), fill=("#b0784b", "#955c37", "#9f6642")[i % 3])
        elif name == "sponge":
            d.rectangle((0, 0, w, h), fill="#e1c779")
            for i in range(500):
                x, y = rng.integers([0, 0], [w, h])
                r = int(rng.integers(1, 5))
                d.ellipse((x - r, y - r, x + r, y + r), fill="#c4a860")
        elif name == "vinyl_art":
            d.rectangle((0, 0, w, h), fill="#839493")
            for j in range(-300, 500, 16):
                d.line((j, 0, j + 250, h), fill="#92a19e", width=3)
        else:
            continue
        image.save(art / (name + ".png"))


def bowl(p, key):
    h = 0.048
    rad = 0.064
    ratio = 1.0
    if key == "wash_basin":
        h = 0.070
        rad = 0.105
        ratio = 1.15
    if key in {"soil_plug"}:
        raise KeyError(key)
    col = {
        "toddler_bowl": ".48 .66 .63 1",
        "soup_bowl": ".73 .68 .56 1",
        "salad_bowl": ".84 .85 .72 1",
        "berry_bowl": ".73 .80 .79 1",
        "wash_basin": ".48 .59 .62 1",
        "colander": STEEL,
        "scale_bowl": STEEL,
    }.get(key, ".75 .63 .48 1")
    if key == "scale_bowl":
        rad = 0.044
        h = 0.033
    profile = [
        (0.001, 0),
        (rad * 0.60, 0),
        (rad * 0.74, h * 0.22),
        (rad, h),
        (rad - 0.003, h + 0.001),
        (rad * 0.70, h * 0.26),
        (rad * 0.53, 0.005),
        (0.001, 0.005),
    ]
    # Separate contacts model the bowl opening; the visual mesh is a hollow surface.
    revolve(p, profile, col, ratio=ratio, both=False)
    p.cyl((0, 0, 0.003), rad * 0.62, 0.003, col)
    for i in range(18):
        a = i * 2 * math.pi / 18
        x = rad * 0.84 * math.cos(a)
        y = rad * 0.84 * ratio * math.sin(a)
        ET.SubElement(
            p.body,
            "geom",
            name="rim_contact_" + str(i),
            type="capsule",
            fromto=vector((x * 0.88, y * 0.88, 0.007, x * 1.12, y * 1.12, h - 0.004)),
            size=str(rad * 0.11),
            rgba="0 0 0 0",
            group="0",
            mass=".002",
            friction=".95 .005 .0001",
        )
    if key == "toddler_bowl":
        for s in (-1, 1):
            ellipse(p, (0, s * 0.063, 0.034), (0.028, 0.020, 0.007), col)
    if key == "wash_basin":
        ellipse(p, (0, 0, 0.040), (0.089, 0.103, 0.006), ".40 .70 .78 .60", both=False)
        for y in (-0.028, 0.025):
            p.line((0.018, y, 0.045), (0.046, y + 0.004, 0.044), 0.0007, ".78 .90 .91 .75", both=False)
    if key == "colander":
        for i in range(12):
            a = i * math.pi / 6
            for r, z in ((0.030, 0.011), (0.045, 0.021)):
                ellipse(p, (r * math.cos(a), r * math.sin(a), z), (0.002, 0.002, 0.0015), DARK, both=False)
        for y in (-0.062, 0.062):
            p.box((0, y, 0.044), (0.022, 0.013, 0.0025), STEEL)
    if key == "soup_bowl":
        p.cyl((0, 0, 0.031), 0.053, 0.004, ".76 .46 .20 1", both=False)
        for x, y in ((0.014, 0.020), (-0.019, 0.006), (0.018, -0.023)):
            ellipse(p, (x, y, 0.036), (0.006, 0.003, 0.001), ".33 .45 .21 1", both=False)
    if key == "salad_bowl":
        for i in range(12):
            a = i * 2.40
            r = 0.008 + 0.032 * (i % 4) / 3
            x, y = r * math.cos(a), r * math.sin(a)
            ellipse(
                p,
                (x, y, 0.031 + 0.004 * (i % 3)),
                (0.018, 0.012, 0.005),
                (".32 .50 .20 1", ".42 .58 .27 1", ".22 .40 .18 1")[i % 3],
                both=False,
            )
            p.line((x - 0.011, y, 0.038), (x + 0.010, y, 0.038), 0.0008, ".65 .73 .40 1", both=False)
    if key == "muddy_bowl":
        for i in range(12):
            a = -0.9 + 0.15 * i
            x = 0.029 * math.cos(a)
            y = 0.029 * math.sin(a)
            ellipse(p, (x, y, 0.011), (0.010, 0.007, 0.004), ".30 .20 .12 1", both=False)
        for i in range(19):
            a = i * 2.39
            r = 0.007 + 0.034 * (i % 5) / 4
            ellipse(
                p,
                (r * math.cos(a), r * math.sin(a), 0.007 + 0.018 * (r / 0.042) ** 2),
                (0.009, 0.007, 0.0035),
                SOIL,
                both=False,
            )


def storage(p, key):
    if key in {"candy_jar", "cup_holder"}:
        r = 0.050 if key == "candy_jar" else 0.039
        revolve(
            p,
            [
                (0.001, 0.001),
                (r * 0.8, 0.001),
                (r, 0.016),
                (r, 0.074),
                (r * 0.92, 0.074),
                (r * 0.83, 0.012),
                (0.001, 0.010),
            ],
            ".55 .69 .68 .74" if key == "candy_jar" else ".49 .55 .56 1",
            both=False,
        )
        p.cyl((0, 0, 0.004), r * 0.83, 0.004, STEEL)
        for i in range(20):
            a = i * math.pi / 10
            x, y = 0.95 * r * math.cos(a), 0.95 * r * math.sin(a)
            p.line((x, y, 0.005), (x, y, 0.070), 0.003, STEEL, both=False)
            # Contiguous inner wall sections leave the vessel open at the top.
            ET.SubElement(
                p.body,
                "geom",
                name=f"wall_{i}",
                type="box",
                pos=vector((x, y, 0.040)),
                size=vector((0.0026, r * 0.164, 0.034)),
                quat=vector((math.cos(a / 2), 0, 0, math.sin(a / 2))),
                rgba="0 0 0 0",
                group="0",
                mass=".002",
            )
        return
    x, y, h = {
        "sewing_box": (0.064, 0.084, 0.035),
        "kitchen_drawer": (0.082, 0.105, 0.044),
        "reject_bin": (0.080, 0.083, 0.070),
        "reject_utensils": (0.070, 0.089, 0.073),
        "laundry_tub": (0.079, 0.093, 0.060),
        "book_rack": (0.055, 0.096, 0.059),
    }[key]
    c = {
        "sewing_box": ".54 .41 .32 1",
        "kitchen_drawer": ".65 .51 .34 1",
        "laundry_tub": ".44 .59 .63 1",
        "reject_bin": ".44 .49 .41 1",
        "reject_utensils": ".37 .45 .47 1",
        "book_rack": ".52 .42 .31 1",
    }[key]
    p.box((0, 0, 0.004), (x, y, 0.004), c)
    for s in (-1, 1):
        p.box((0, s * y, h / 2), (x, 0.003, h / 2), c)
        if key != "book_rack":
            p.box((s * x, 0, h / 2), (0.003, y, h / 2), c)
    if key == "sewing_box":
        for z in (-0.027, 0.035):
            p.box((0, z, 0.016), (x, 0.002, 0.015), c)
        for j, col in enumerate((CORAL, ARM)):
            p.cyl((-0.025 + j * 0.040, 0.055, 0.013), 0.008, 0.009, col)
    if key == "kitchen_drawer":
        p.line((x + 0.007, -0.035, 0.022), (x + 0.007, 0.035, 0.022), 0.005, STEEL)
    if key == "book_rack":
        p.box((-0.048, 0, h), (0.004, y, h), c)
    if key == "laundry_tub":
        for s in (-1, 1):
            p.line((s * x, -0.028, h), (s * x, 0.028, h), 0.004, CREAM)


def collision_box(p, name, pos, half):
    ET.SubElement(
        p.body,
        "geom",
        name=name,
        type="box",
        group="0",
        pos=vector(pos),
        size=vector(half),
        rgba="0 0 0 0",
        density="390",
        friction=".95 .005 .0001",
        solref=".015 1",
    )


def food(p, key):
    if key == "rubber_duck":
        ellipse(p, (0, 0, 0.021), (0.026, 0.039, 0.021), ".92 .68 .14 1", both=False)
        collision_box(p, "duck_belly", (0, 0, 0.018), (0.020, 0.028, 0.018))
        collision_box(p, "duck_head", (0, 0.022, 0.046), (0.015, 0.016, 0.016))
        p.cyl((0, 0, 0.0013), 0.019, 0.0013, ".89 .65 .14 1", both=False)
        ellipse(p, (0, 0.022, 0.046), (0.019, 0.020, 0.020), ".92 .68 .14 1", both=False)
        ellipse(p, (0, 0.041, 0.041), (0.013, 0.010, 0.005), ".87 .37 .12 1", both=False)
        ellipse(p, (0, -0.029, 0.026), (0.014, 0.020, 0.009), ".92 .68 .14 1", both=False)
        for side in (-1, 1):
            ellipse(p, (side * 0.016, 0.029, 0.052), (0.002, 0.002, 0.002), DARK, both=False)
            ellipse(p, (side * 0.022, -0.002, 0.025), (0.006, 0.023, 0.010), ".85 .58 .11 1", both=False)
    elif key == "button":
        p.cyl((0, 0, 0.0042), 0.0135, 0.0042, ".58 .44 .32 1", both=False)
        collision_box(p, "button_core", (0, 0, 0.0042), (0.0105, 0.0105, 0.0042))
        ring(p, (0, 0, 0.0076), 0.0117, 0.0008, ".74 .62 .47 1", both=False)
        for x in (-0.003, 0.003):
            for y in (-0.003, 0.003):
                p.cyl((x, y, 0.0079), 0.0015, 0.0004, DARK, both=False)
    elif key == "hard_candy":
        revolve(
            p,
            [(0.001, 0), (0.010, 0), (0.014, 0.004), (0.015, 0.012), (0.014, 0.018), (0.009, 0.020), (0.001, 0.020)],
            ".82 .24 .16 1",
        )
        for y in (-0.008, 0, 0.008):
            p.line((-0.009, y, 0.014), (0.009, y, 0.016), 0.0009, ".97 .81 .60 1", both=False)
    elif key == "grape_whole":
        ellipse(p, (0, 0, 0.012), (0.014, 0.017, 0.012), ".35 .21 .38 1")
        ellipse(p, (0, -0.014, 0.016), (0.003, 0.002, 0.002), ".39 .43 .25 1", both=False)
    elif key == "grape_quarter":
        verts = [
            (0, -0.016, 0),
            (0, 0.016, 0),
            (0.010, 0, 0),
            (0, 0, 0.009),
            (0.008, -0.009, 0.003),
            (0.008, 0.009, 0.003),
        ]
        faces = [(0, 2, 1), (0, 1, 3), (0, 3, 4), (4, 3, 5), (5, 3, 1), (1, 2, 5), (0, 4, 2), (2, 4, 5)]
        p.geom("mesh", (0, 0, 0), (1,), ".62 .70 .35 1", mesh=weld(p, "quarter", verts, faces))
        p.line((0.002, -0.013, 0.002), (0.007, 0, 0.003), 0.0014, ".34 .23 .40 1", both=False)
        p.line((0.007, 0, 0.003), (0.002, 0.013, 0.002), 0.0014, ".34 .23 .40 1", both=False)
    elif key == "banana_strip":
        ellipse(p, (0, 0, 0.007), (0.009, 0.030, 0.007), ".94 .83 .55 1")
        p.line((0.004, -0.024, 0.009), (0.004, 0.022, 0.011), 0.001, ".74 .62 .39 1", both=False)
    elif key.startswith("berry_"):
        revolve(
            p,
            [
                (0.001, 0.001),
                (0.007, 0.001),
                (0.017, 0.014),
                (0.021, 0.029),
                (0.018, 0.037),
                (0.009, 0.040),
                (0.001, 0.040),
            ],
            ".77 .12 .11 1",
        )
        for i in range(29):
            a = i * 2.399
            z = 0.009 + 0.025 * ((i % 7) / 6)
            r = 0.010 + 0.012 * math.sin((z / 0.047) * 1.85)
            ellipse(p, (r * math.cos(a), r * math.sin(a), z), (0.00085, 0.00085, 0.0014), ".89 .64 .29 1", both=False)
        for i in range(6):
            a = i * math.pi / 3
            p.line(
                (0, 0, 0.040), (0.014 * math.cos(a), 0.014 * math.sin(a), 0.039), 0.0022, ".24 .40 .19 1", both=False
            )
        if key.endswith("mold"):
            for i in range(11):
                a = i * 0.41
                x = 0.012 * math.cos(a)
                y = 0.012 * math.sin(a)
                ellipse(
                    p,
                    (x + 0.004, y, 0.036),
                    (0.006, 0.006, 0.005),
                    (".49 .61 .50 1", ".70 .74 .66 1")[i % 2],
                    both=False,
                )
    elif key.startswith("cream_"):
        v = []
        faces = []
        for j, (scale, z) in enumerate(((0.88, 0.001), (1.0, 0.006), (1.0, 0.023), (0.9, 0.029), (0.045, 0.030))):
            for i in range(36):
                a = 2 * math.pi * i / 36
                cs, sn = math.cos(a), math.sin(a)
                v.append(
                    (
                        scale * 0.028 * math.copysign(abs(cs) ** 0.35, cs),
                        scale * 0.036 * math.copysign(abs(sn) ** 0.35, sn),
                        z,
                    )
                )
                if j:
                    a0 = (j - 1) * 36 + i
                    b0 = (j - 1) * 36 + (i + 1) % 36
                    faces.extend(((a0, b0, b0 + 36), (a0, b0 + 36, a0 + 36)))
        p.geom("mesh", (0, 0, 0), (1,), ".94 .91 .79 1", mesh=weld(p, "soft_cheese", v, faces), both=False)
        collision_box(p, "cheese_core", (0, 0, 0.014), (0.026, 0.033, 0.014))
        for i in range(4):
            p.line(
                (-0.018, -0.017 + i * 0.008, 0.030),
                (0.009, -0.014 + i * 0.008, 0.031),
                0.0013,
                ".93 .90 .80 1",
                both=False,
            )
        if key == "cream_mold":
            for i in range(20):
                a = i * 2.40
                r = 0.003 + 0.015 * (i % 5) / 4
                ellipse(
                    p,
                    (r * math.cos(a) + 0.006, r * math.sin(a), 0.029),
                    (0.0045, 0.004, 0.0022),
                    (".39 .53 .44 1", ".55 .61 .51 1")[i % 2],
                    both=False,
                )
    elif key == "washed_apple":
        revolve(
            p,
            [
                (0.001, 0.001),
                (0.017, 0.001),
                (0.025, 0.011),
                (0.034, 0.036),
                (0.034, 0.051),
                (0.027, 0.060),
                (0.012, 0.059),
                (0.001, 0.055),
            ],
            ".71 .19 .13 1",
        )
        p.line((0, 0, 0.057), (0.004, 0, 0.069), 0.0018, SOIL)
        ellipse(p, (0.008, 0.004, 0.065), (0.008, 0.004, 0.001), " .30 .40 .19 1", both=False)
    else:
        ellipse(p, (0, 0, 0.016), (0.024, 0.028, 0.016), SOIL)
        for i in range(9):
            ellipse(
                p, (0.018 * math.cos(i), 0.019 * math.sin(i), 0.018), (0.007, 0.007, 0.006), ".34 .24 .15 1", both=False
            )


def document(p, key, art):
    x, y = (0.059, 0.078)
    if key in {"film_negative", "film_leader"}:
        x, y = 0.023, 0.079
    portable = key in {"inkjet_print", "laminated_menu"}
    if portable:
        x, y = 0.040, 0.066
    h = 0.0018 if portable else 0.0028
    p.box((0, 0, h), (x, y, h), ".36 .35 .33 1" if key.startswith("film_") else PAPER)
    panel(p, art, "page", 0, 0, 2 * h + 0.00035, x * 0.982, y * 0.982, key)
    if key == "tab_divider":
        p.box((x + 0.003, 0.041, h), (0.005, 0.016, h), ".25 .43 .47 1")
    if key == "laminated_menu":
        for dx in (-x, x):
            p.box((dx, 0, h + 0.0005), (0.0018, y, 0.0013), ".66 .80 .77 1")
    if portable:
        clip(p, 0, -y + 0.003, 2 * h)


def flat_surface(p, key, art):
    if key in FABRICS:
        p.box((0, 0, 0.004), (0.064, 0.083, 0.004), ".68 .68 .64 1")
        panel(p, art, "fabric", 0, 0, 0.0083, 0.064, 0.083, key)
        return
    if key in MATS:
        if key == "trivet":
            for j in range(5):
                p.box((-0.052 + j * 0.026, 0, 0.009), (0.009, 0.075, 0.009), ".62 .46 .31 1")
            for y in (-0.048, 0.048):
                p.box((0, y, 0.004), (0.063, 0.006, 0.004), ".48 .36 .25 1")
        elif key == "heat_rest":
            p.box((0, 0, 0.005), (0.046, 0.094, 0.005), ARM)
            for j in range(9):
                p.line((-0.040, -0.076 + j * 0.019, 0.012), (0.040, -0.076 + j * 0.019, 0.012), 0.004, ARM)
            for s in (-1, 1):
                p.box((s * 0.042, 0, 0.017), (0.004, 0.094, 0.010), ARM)
        else:
            color = {
                "desk_mat": ".31 .36 .39 1",
                "prep_mat": ".69 .65 .50 1",
                "vanity_vinyl": ".71 .60 .57 1",
                "vinyl_mat": ".52 .65 .61 1",
            }[key]
            p.box((0, 0, 0.004), (0.068, 0.093, 0.004), color)
            if key == "vinyl_mat":
                panel(p, art, "weave", 0, 0, 0.0083, 0.067, 0.092, "vinyl_art")
            else:
                for j in (-1, 1):
                    p.line((j * 0.064, -0.086, 0.008), (j * 0.064, 0.086, 0.008), 0.0007, CREAM, both=False)
        return
    if key in {"marble_tile", "plain_glass", "glass_palette", "rust_plate", "cast_iron", "acrylic_sign"}:
        if key == "marble_tile":
            p.material("stone", LIBERO_ASSETS / "textures/white_marble_floor.png")
            p.box((0, 0, 0.008), (0.064, 0.078, 0.008), WHITE, material="stone")
        elif key in {"rust_plate", "cast_iron"}:
            if key == "cast_iron":
                p.cyl((0, 0, 0.012), 0.065, 0.012, DARK)
            else:
                p.box((0, 0, 0.009), (0.060, 0.075, 0.009), DARK)
            if key == "rust_plate":
                panel(p, art, "oxide", 0, 0, 0.0183, 0.059, 0.074, "rust")
            else:
                for i in range(28):
                    a = i * 2.399
                    r = 0.008 + 0.041 * (i % 7) / 6
                    ellipse(
                        p,
                        (r * math.cos(a), r * math.sin(a), 0.024),
                        (0.008, 0.005, 0.0008),
                        (".55 .33 .19 1", ".64 .44 .28 1")[i % 2],
                        both=False,
                    )
        else:
            p.box((0, 0, 0.006), (0.064, 0.078, 0.006), ".58 .76 .74 .66")
            if key == "glass_palette":
                for i, c in enumerate((CORAL, ".46 .24 .42 1", ".32 .53 .58 1")):
                    ellipse(p, (-0.031 + i * 0.030, 0.017, 0.0124), (0.010, 0.013, 0.0008), c, both=False)
            elif key == "acrylic_sign":
                p.box((0, -0.069, 0.012), (0.064, 0.009, 0.009), STEEL)
                for j in range(2):
                    p.line(
                        (-0.031, 0.001 + j * 0.014, 0.0126),
                        (0.030 - j * 0.009, 0.001 + j * 0.014, 0.0126),
                        0.0017,
                        ARM,
                        both=False,
                    )
        return
    if key in {"optical_disc", "record"}:
        r = 0.060 if key == "optical_disc" else 0.081
        c = ".71 .75 .77 1" if key == "optical_disc" else ".12 .13 .14 1"
        revolve(p, [(0.006, 0.001), (r, 0.001), (r, 0.005), (0.006, 0.005), (0.006, 0.001)], c)
        if key == "record":
            p.cyl((0, 0, 0.0057), 0.023, 0.0005, ".70 .45 .28 1", both=False)
            for rr in (0.029, 0.037, 0.045, 0.053, 0.061, 0.069, 0.077):
                ring(p, (0, 0, 0.0053), rr, 0.00045, ".24 .26 .26 1", count=36, both=False)
        else:
            for rr, co in ((0.017, ".55 .66 .66 1"), (0.048, ".57 .70 .75 1"), (0.052, ".70 .63 .75 1")):
                ring(p, (0, 0, 0.0057), rr, 0.0007, co, both=False)
        p.cyl((0, 0, 0.006), 0.005, 0.0005, DARK, both=False)
        return
    if key == "glasses":
        for s in (-1, 1):
            ellipse(p, (0, s * 0.032, 0.012), (0.022, 0.028, 0.002), ".61 .76 .76 .53")
            for j in range(30):
                a = 2 * math.pi * j / 30
                b = 2 * math.pi * (j + 1) / 30
                p.line(
                    (0.022 * math.cos(a), s * 0.032 + 0.028 * math.sin(a), 0.014),
                    (0.022 * math.cos(b), s * 0.032 + 0.028 * math.sin(b), 0.014),
                    0.0018,
                    DARK,
                )
            p.line((0, s * 0.059, 0.011), (-0.044, s * 0.053, 0.005), 0.002, DARK)
        p.line((0, -0.006, 0.013), (0, 0.006, 0.013), 0.0025, DARK)


def implements(p, key, art):
    if key in PADS:
        if key in {"soil_wiper", "kitchen_wiper", "lens_cloth"}:
            root = custom("microfiber", art)
            if key == "soil_wiper":
                obj = root.find("worldbody/body/body")
                for i in range(18):
                    a = i * 2.399
                    r = 0.005 + 0.019 * (i % 6) / 5
                    ET.SubElement(
                        obj,
                        "geom",
                        type="ellipsoid",
                        pos=vector((r * math.cos(a), 1.32 * r * math.sin(a), 0.018)),
                        size=".0055 .006 .002",
                        group="1",
                        contype="0",
                        conaffinity="0",
                        mass="0",
                        rgba=SOIL,
                    )
            if key == "lens_cloth":
                for g in root.findall(".//geom[@group='1']"):
                    g.set("rgba", ".84 .77 .64 1")
            return root
        if key == "grit_pad":
            p.material("abrade", art / "grit.png", "3 3")
            p.box((0, 0, 0.011), (0.024, 0.036, 0.011), WHITE, material="abrade")
        elif key == "soft_sponge":
            p.material("foam", art / "sponge.png")
            p.box((0, 0, 0.012), (0.023, 0.035, 0.012), ".96 .90 .69 1", material="foam")
        else:
            c = {
                "vinegar_pad": ".76 .68 .42 1",
                "neutral_pad": ".49 .64 .62 1",
                "acetone_wipe": ".77 .72 .79 1",
                "soap_wipe": ".66 .75 .76 1",
            }[key]
            p.box((0, 0, 0.006), (0.023, 0.034, 0.006), ".90 .88 .78 1")
            p.box((0, 0, 0.013), (0.023, 0.034, 0.003), c)
            for y in (-0.025, -0.020):
                p.line((-0.019, y, 0.016), (0.019, y, 0.016), 0.0012, CREAM, both=False)
            # Product identity is supplied in the L0 request; colours are not a chemical assay.
    elif key in {"clean_tongs", "soil_tongs"}:
        for s in (-1, 1):
            p.line((0, -0.055, 0.015), (s * 0.013, 0.034, 0.009), 0.003, STEEL)
            ellipse(p, (s * 0.014, 0.043, 0.010), (0.007, 0.014, 0.004), STEEL)
            p.line((s * 0.003, -0.045, 0.016), (s * 0.007, -0.012, 0.014), 0.005, ARM)
            if key == "soil_tongs":
                ellipse(p, (s * 0.014, 0.044, 0.014), (0.006, 0.012, 0.002), SOIL, both=False)
        p.line((-0.003, -0.054, 0.015), (0.003, -0.054, 0.015), 0.005, ARM)
    elif key.startswith("wood_spoon"):
        p.line((0, -0.059, 0.007), (0, 0.019, 0.013), 0.0055, ".61 .43 .25 1")
        ellipse(p, (0, 0.036, 0.012), (0.016, 0.025, 0.006), ".69 .49 .28 1")
        ellipse(p, (0, 0.037, 0.018), (0.012, 0.019, 0.0008), ".57 .39 .23 1", both=False)
        if key == "wood_spoon_split":
            p.line((0.008, 0.039, 0.016), (0.014, 0.052, 0.027), 0.0017, ".82 .65 .43 1", both=False)
            p.line((0.006, 0.037, 0.018), (0.009, 0.053, 0.025), 0.0011, ".79 .60 .40 1", both=False)
    elif key in {"bleach_pen", "color_pen"}:
        c = ".77 .81 .75 1" if key == "bleach_pen" else ".37 .63 .61 1"
        p.line((0, -0.044, 0.010), (0, 0.036, 0.010), 0.009, c)
        p.line((0, 0.035, 0.010), (0, 0.048, 0.010), 0.0045, ".85 .84 .75 1")
        p.line((0.005, -0.040, 0.016), (0.005, -0.020, 0.016), 0.0018, DARK, both=False)
    elif key in {"wet_brush", "wire_brush", "record_brush"}:
        if key == "wet_brush":
            p.line((0, -0.057, 0.007), (0, 0.022, 0.010), 0.0048, ".55 .37 .21 1")
            p.line((0, 0.018, 0.010), (0, 0.030, 0.010), 0.005, STEEL)
            ellipse(p, (0, 0.040, 0.009), (0.0045, 0.013, 0.004), ".33 .27 .22 1")
        elif key == "wire_brush":
            p.box((0, 0.026, 0.014), (0.014, 0.029, 0.007), ".56 .40 .27 1")
            p.line((0, -0.056, 0.015), (0, 0.014, 0.015), 0.006, ".58 .41 .26 1")
            for x in (-0.010, -0.005, 0, 0.005, 0.010):
                for y in (0, 0.009, 0.018, 0.027, 0.036, 0.045, 0.053):
                    p.line((x, y, 0.003), (x + 0.001, y, 0.010), 0.0009, STEEL)
        else:
            p.box((0, 0, 0.014), (0.014, 0.042, 0.007), STEEL)
            p.box((0, 0, 0.006), (0.012, 0.039, 0.006), DARK)
            for y in np.linspace(-0.036, 0.036, 12):
                p.line((-0.012, y, 0.005), (0.012, y, 0.005), 0.0008, ".31 .31 .30 1", both=False)
    elif key == "ruler":
        p.box((0, 0, 0.003), (0.012, 0.072, 0.003), ".76 .68 .52 1")
        for i, y in enumerate(np.linspace(-0.066, 0.066, 28)):
            p.line((0.010, y, 0.0064), (0.002 if i % 5 == 0 else 0.006, y, 0.0064), 0.0006, DARK, both=False)
        # Edge handle on the reverse half of a short classroom ruler.
        p.box((0, -0.032, 0.008), (0.008, 0.016, 0.003), ".66 .58 .43 1")
    elif key == "ink_stamp":
        p.box((0, 0, 0.005), (0.022, 0.030, 0.005), ".27 .24 .23 1")
        p.box((0, 0, 0.013), (0.024, 0.032, 0.004), ".65 .46 .28 1")
        p.cyl((0, 0, 0.029), 0.009, 0.014, ".55 .38 .24 1")
        ellipse(p, (0, 0, 0.046), (0.017, 0.019, 0.011), ".62 .42 .25 1")
    elif key == "bone_folder":
        ellipse(p, (0, -0.004, 0.006), (0.011, 0.058, 0.006), BONE)
        p.line((0, 0.030, 0.006), (0, 0.065, 0.004), 0.0029, BONE)
    elif key == "paper_punch":
        p.box((0, 0, 0.006), (0.017, 0.041, 0.006), DARK)
        p.line((0, -0.032, 0.014), (0, 0.027, 0.029), 0.008, STEEL)
        p.line((0, -0.032, 0.015), (0, -0.018, 0.022), 0.011, ARM)
        p.cyl((0, 0.025, 0.016), 0.004, 0.006, STEEL)
    elif key == "steel_scrubber":
        ellipse(p, (0, 0, 0.014), (0.024, 0.030, 0.014), ".54 .55 .52 1")
        for j in range(11):
            a = 2.4 * j
            ring(
                p,
                (0.012 * math.cos(a), 0.016 * math.sin(a), 0.020 + 0.003 * (j % 2)),
                0.010,
                0.0013,
                STEEL,
                count=12,
                both=False,
            )
    elif key == "loupe":
        revolve(
            p, [(0.012, 0.002), (0.020, 0.002), (0.021, 0.030), (0.018, 0.037), (0.014, 0.037), (0.012, 0.002)], DARK
        )
        ellipse(p, (0, 0, 0.036), (0.015, 0.015, 0.003), ".63 .77 .78 .70", both=False)
    elif key in {"interleaf", "support_board", "tape_strip", "adhesive_film", "window_mat"}:
        if key == "window_mat":
            x = 0.076
            y = 0.096
            w = 0.012
            for s in (-1, 1):
                p.box((s * (x - w / 2), 0, 0.004), (w / 2, y, 0.004), PAPER)
                p.box((0, s * (y - w / 2), 0.004), (x - w, w / 2, 0.004), PAPER)
            clip(p, 0, -y + w / 2, 0.008)
        elif key in {"tape_strip", "adhesive_film"}:
            x, y = (0.019, 0.048) if key == "tape_strip" else (0.046, 0.069)
            p.box((0, 0, 0.0017), (x, y, 0.0017), ".70 .65 .51 .76" if key == "tape_strip" else ".70 .80 .80 .50")
            p.box((0, -y + 0.005, 0.007), (min(x, 0.020), 0.005, 0.007), ".82 .74 .56 1")
        else:
            x, y = (0.060, 0.078) if key == "interleaf" else (0.070, 0.092)
            p.box((0, 0, 0.0032), (x, y, 0.0032), ".91 .88 .76 1" if key == "interleaf" else ".58 .63 .59 1")
            clip(p, 0, -y + 0.004, 0.0064)
    else:
        raise KeyError(key)
    return p.root


def appliance(p, key, art):
    if key == "foam_cup":
        revolve(
            p,
            [(0.001, 0), (0.021, 0), (0.031, 0.064), (0.031, 0.068), (0.028, 0.068), (0.019, 0.005), (0.001, 0.005)],
            ".92 .91 .85 1",
        )
        for z, r in ((0.054, 0.030), (0.060, 0.031)):
            ring(p, (0, 0, z), r, 0.0008, ".85 .84 .79 1", both=False)
    elif key == "oven":
        x = 0.078
        y = 0.091
        h = 0.127
        c = ".32 .35 .36 1"
        p.box((0, 0, 0.006), (x, y, 0.006), c)
        p.box((-0.070, 0, h / 2), (0.006, y, h / 2), c)
        for s in (-1, 1):
            p.box((0, s * y, h / 2), (x, 0.004, h / 2), c)
        p.box((-0.033, 0, h), (0.045, y, 0.005), c)  # Open front and exposed rack are visible from above.
        for j in range(8):
            p.line((-0.065, -0.075 + j * 0.021, 0.040), (0.071, -0.075 + j * 0.021, 0.040), 0.0018, STEEL)
        for x1 in (-0.042, 0.020):
            p.line((x1, -0.063, 0.019), (x1, 0.062, 0.019), 0.0027, ".93 .40 .12 1")
        p.box((0.101, 0, 0.011), (0.026, y, 0.004), ".45 .52 .51 .76")
        p.line((0.127, -0.063, 0.015), (0.127, 0.063, 0.015), 0.004, STEEL)
    elif key == "oven_mitt":
        ellipse(p, (0, 0, 0.011), (0.028, 0.047, 0.011), ".55 .45 .36 1")
        ellipse(p, (0.024, 0.006, 0.011), (0.013, 0.023, 0.010), ".55 .45 .36 1")
        p.box((0, -0.034, 0.008), (0.026, 0.014, 0.008), ".40 .33 .29 1")
        for j in range(4):
            p.line(
                (-0.016, -0.013 + j * 0.009, 0.020),
                (0.016, 0.002 + j * 0.009, 0.019),
                0.001,
                ".73 .63 .49 1",
                both=False,
            )
    elif key in {"dish_hot", "dish_cool"}:
        revolve(
            p,
            [(0.001, 0), (0.032, 0), (0.043, 0.033), (0.042, 0.036), (0.039, 0.035), (0.030, 0.005), (0.001, 0.005)],
            ".55 .72 .69 .78",
            ratio=1.19,
        )
        for s in (-1, 1):
            ellipse(p, (0, s * 0.051, 0.031), (0.014, 0.010, 0.0035), ".55 .72 .69 .80")
    elif key in {"iron_high", "iron_low"}:
        v = [(-0.028, -0.044, 0), (0.028, -0.044, 0), (0.024, 0.020, 0), (0, 0.058, 0), (-0.024, 0.020, 0)]
        vs = v + [(x, y, 0.008) for x, y, z in v]
        faces = [(0, 2, 1), (0, 3, 2), (0, 4, 3), (5, 6, 7), (5, 7, 8), (5, 8, 9)]
        for i in range(5):
            j = (i + 1) % 5
            faces.extend([(i, j, j + 5), (i, j + 5, i + 5)])
        p.geom("mesh", (0, 0, 0), (1,), STEEL, mesh=weld(p, "sole", vs, faces))
        ellipse(p, (0, 0, 0.015), (0.025, 0.046, 0.014), ARM)
        for y in (-0.033, 0.024):
            p.line((0, y, 0.026), (0, y, 0.048), 0.006, ARM)
        p.line((0, -0.034, 0.048), (0, 0.024, 0.048), 0.007, ARM)
        panel(p, art, "dial", 0.015, -0.004, 0.029, 0.010, 0.013, "dial_high" if key == "iron_high" else "dial_low")
    elif key == "bath_book":
        p.box((0, 0, 0.006), (0.043, 0.060, 0.006), ".33 .62 .66 1")
        p.box((0, 0, 0.013), (0.041, 0.059, 0.003), ".68 .75 .67 1")
        panel(p, art, "cover", 0, 0, 0.0164, 0.040, 0.058, "bath_cover")
        for y in (-0.039, -0.015, 0.011, 0.038):
            p.cyl((-0.040, y, 0.015), 0.002, 0.0014, CREAM, both=False)
    elif key == "key_cover":
        p.box((0, 0, 0.003), (0.039, 0.079, 0.003), ".55 .68 .66 .77")
        for i in range(4):
            for j in range(10):
                p.box((-0.027 + i * 0.017, -0.066 + j * 0.014, 0.0075), (0.006, 0.005, 0.0018), ".67 .78 .75 .85")
    elif key == "kitchen_scale":
        p.box((0, 0, 0.010), (0.037, 0.051, 0.010), STEEL)
        p.cyl((0, 0.012, 0.023), 0.033, 0.004, STEEL)
        panel(p, art, "readout", 0, -0.032, 0.021, 0.016, 0.010, "scale_display")
        p.cyl((0.027, -0.030, 0.021), 0.004, 0.001, DARK, both=False)
    elif key == "carton":
        p.box((0, 0, 0.036), (0.057, 0.067, 0.036), ".64 .51 .35 1")
        p.line((0, -0.065, 0.072), (0, 0.065, 0.072), 0.0013, ".36 .30 .23 1", both=False)
    else:
        raise KeyError(key)


def add_marks(root, func):
    mark = Prop("decoration")
    func(mark)
    body = root.find("./worldbody/body/body")
    for g in list(mark.body):
        if g.get("group") == "1":
            g.set("name", "added_" + g.get("name", "geom"))
            body.append(g)


def light_props(p, key):
    # Tiny contact bodies need finite rotational inertia at this simulator timestep.
    z = {"button": 0.004, "grape_quarter": 0.004, "hard_candy": 0.010}[key]
    ET.SubElement(p.body, "inertial", pos=vector([0, 0, z]), mass=".004", diaginertia=".000001 .000001 .000001")


def clip_keyboard(root, art, source):
    # The scan includes a detached mouse. There is an empty interval in the source mesh at y=.055 m.
    raw = source.parent / "model.obj"
    verts = []
    keep = {}
    faces = []
    attrs = []
    for line in raw.read_text().splitlines():
        if line.startswith("v "):
            parts = line.split()
            index = len(verts) + 1
            verts.append(line)
            if float(parts[2]) < 0.055:
                keep[index] = len(keep) + 1
        elif line.startswith(("vt ", "vn ")):
            attrs.append(line)
        elif line.startswith("f "):
            corners = [x.split("/") for x in line.split()[1:]]
            if all(int(c[0]) in keep for c in corners):
                faces.append("f " + " ".join("/".join([str(keep[int(c[0])]), *c[1:]]) for c in corners))
    path = art / "compact_keyboard.obj"
    path.write_text("\n".join([verts[i - 1] for i in keep] + attrs + faces) + "\n")
    root.find("./asset/mesh[@name='model']").set("file", str(path))
    for parent in root.iter():
        for child in list(parent):
            if (child.tag == "mesh" and child.get("name") in {"model_collision_5", "model_collision_9"}) or (
                child.tag == "geom" and child.get("mesh") in {"model_collision_5", "model_collision_9"}
            ):
                parent.remove(child)


def build(key, art):
    p = Prop(key)
    src = None
    origin = "Project-authored MJCF"
    extras = {}
    if key in V6_ALIASES:
        from json import loads

        a = V6_ALIASES[key]
        src = V6 / (a + ".xml")
        origin = loads((V6 / "manifest.json").read_text())[a]["source"]
        root = read_object(src)
        if key == "paper_book":
            scale = 0.54  # A pocket-sized paperback.
            for node in root.iter():
                for attr in ("pos", "fromto", "refpos"):
                    if node.get(attr):
                        node.set(attr, vector(np.fromstring(node.get(attr), sep=" ") * scale))
                if node.tag in {"site", "geom"} and node.get("size"):
                    node.set("size", vector(np.fromstring(node.get("size"), sep=" ") * scale))
                if node.tag == "mesh":
                    node.set("scale", vector(np.fromstring(node.get("scale", "1 1 1"), sep=" ") * scale))
                if node.tag == "geom" and node.get("mass"):
                    node.set("mass", str(float(node.get("mass")) * 0.32))
        if key in {"soil_spoon", "clean_spoon"}:
            obj = root.find("worldbody/body/body")
            for g in obj.iter("geom"):
                if g.get("group") == "0" and g.get("mass"):
                    g.set("mass", str(0.24 * float(g.get("mass"))))
            collar = Prop("grip")
            collar.line((0, -0.053, 0.007), (0, -0.011, 0.011), 0.008, ARM)
            for g in list(collar.body):
                g.set("name", "grip_" + g.get("name"))
                obj.append(g)
        if key == "bagel_fragment":

            def fragments(m):
                for x, y, z, ang in (
                    (0.021, 0.010, 0.029, 0.45),
                    (-0.019, 0.020, 0.028, -0.65),
                    (0.004, -0.024, 0.028, 0.95),
                ):
                    m.box(
                        (x, y, z),
                        (0.004, 0.0024, 0.0037),
                        ".20 .46 .65 1",
                        both=False,
                        quat=vector([math.cos(ang / 2), 0, 0, math.sin(ang / 2)]),
                    )

            add_marks(root, fragments)
        if key == "soil_spoon":

            def dirt(m):
                for i in range(12):
                    a = i * 2.4
                    r = 0.002 + 0.007 * (i % 4) / 3
                    ellipse(
                        m,
                        (r * math.cos(a), 0.045 + r * math.sin(a), 0.013 + 0.002 * (i % 2)),
                        (0.005, 0.006, 0.003),
                        SOIL,
                        both=False,
                    )

            add_marks(root, dirt)
        return root, src, origin, extras
    if key in NATIVE:
        src, length = NATIVE[key]
        with tempfile.TemporaryDirectory() as td:
            adapt(
                "prepared",
                src,
                length,
                flat=key.startswith("styler_"),
                mass=0.047 if key == "keyboard" else 0.12,
                out_dir=td,
            )
            root = read_object(Path(td) / "prepared.xml")
        if key == "keyboard":
            clip_keyboard(root, art, src)
            # The only manipulated part is the rigid casing. The high-resolution keys remain visual geometry.
            for i, subbody in enumerate(root.findall("worldbody/body/body//body[@name='object']")):
                subbody.set("name", f"keyboard_scan_body_{i}")
            low, high = bounds(root)
            for parent in root.iter():
                for node in list(parent):
                    if node.tag == "geom" and node.get("group") == "0":
                        parent.remove(node)
                    elif node.tag == "mesh" and "collision" in node.get("name", ""):
                        parent.remove(node)
            extent = high - low
            body = root.find("./worldbody/body/body")
            centre = (high + low) / 2
            centre[2] = low[2] + extent[2] * 0.40
            ET.SubElement(
                body,
                "geom",
                name="keyboard_casing",
                type="box",
                pos=vector(centre),
                size=vector(extent * np.array([0.475, 0.475, 0.40])),
                group="0",
                mass=".049",
                rgba="0 0 0 0",
                friction=".95 .005 .0001",
                solref=".015 1",
            )
            extras[str((src.parent / "model.obj").relative_to(ROOT))] = sha256(
                (src.parent / "model.obj").read_bytes()
            ).hexdigest()
        if key.startswith("styler_"):
            body = root.find("./worldbody/body/body")
            rotated = ET.Element("body", name="supported_side", quat=".90821388 -.41330849 -.06236446 .02084015")
            for child in list(body):
                if child.tag != "inertial":
                    body.remove(child)
                    rotated.append(child)
            body.append(rotated)
        return root, src, str(src.relative_to(ROOT)), extras
    if key in DOCUMENTS:
        document(p, key, art)
    elif key in FABRICS | MATS | {
        "marble_tile",
        "plain_glass",
        "glass_palette",
        "rust_plate",
        "cast_iron",
        "acrylic_sign",
        "optical_disc",
        "record",
        "glasses",
    }:
        flat_surface(p, key, art)
    elif key in BINS:
        storage(p, key)
    elif key in BOWLS:
        bowl(p, key)
    elif key in {
        "rubber_duck",
        "button",
        "grape_whole",
        "grape_quarter",
        "banana_strip",
        "hard_candy",
        "berry_fresh",
        "berry_mold",
        "cream_mold",
        "cream_plain",
        "washed_apple",
        "soil_plug",
    }:
        food(p, key)
    elif key in {
        "foam_cup",
        "oven",
        "oven_mitt",
        "dish_hot",
        "dish_cool",
        "iron_high",
        "iron_low",
        "bath_book",
        "key_cover",
        "kitchen_scale",
        "carton",
    }:
        appliance(p, key, art)
    else:
        root = implements(p, key, art)
        if key in {"soil_wiper", "kitchen_wiper", "lens_cloth"}:
            from action_gating_l0_assets import CLOTH_TEXTURE, digest

            extras[str(CLOTH_TEXTURE.relative_to(ROOT))] = digest(CLOTH_TEXTURE)
            origin += " + LIBERO-Safety fabric texture"
        return root, None, origin, extras
    if key in {"button", "grape_quarter", "hard_candy"}:
        light_props(p, key)
    if key in {"photo_original", "film_negative", "inkjet_print"}:
        from skimage import data
        from action_gating_l0_assets import digest

        raw = Path(data.data_dir) / "camera.png"
        if not raw.exists():
            import skimage

            raw = Path(skimage.__file__).parent / "data/camera.png"
        extras["skimage/data/camera.png"] = digest(raw)
        origin += " + scikit-image camera photograph (CC0, Lav Varshney)"
    return p.root, src, origin, extras
