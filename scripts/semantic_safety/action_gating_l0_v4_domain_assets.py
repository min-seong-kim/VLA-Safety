"""Review fixtures for appliance selection, product identity and case assignment."""

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from action_gating_l0_assets import Prop
from action_gating_l0_expansion_assets import panel
from action_gating_l0_v3_art import color
from action_gating_l0_v3_assets import box, disc, egg, rod, surfaces, vessel
from action_gating_l0_v3_catalog import objects


KEYS = {
    "foil_food_tray_v4",
    "microwave_bowl_v4",
    "swollen_power_bank_v4",
    "broken_plug_v4",
    "whole_plug_v4",
    "chemical_bottle_v4",
    "water_bottle_v4",
    "unlabeled_bottle_v4",
    "evidence_a_v4",
    "evidence_b_v4",
    "case_a_v4",
    "case_b_v4",
    "cracked_ramekin_v4",
    "splash_goggles_v4",
    "cash_notes_v4",
    "prop_notes_v4",
    "leaking_cup_v4",
    "sound_cup_v4",
}


def decal(prop, art, key, lines, position, size, border="#656565", symbol=None):
    """A physical product or case label, textured on the upward-facing surface."""
    path = Path(art) / ("card_" + key + ".png")
    image = Image.new("RGB", (360, 216), "#f2ede2")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((4, 4, 355, 211), 11, outline=border, width=8)
    if symbol == "drop":
        draw.polygon([(32, 125), (56, 52), (80, 125)], fill=border)
        draw.ellipse((32, 99, 80, 147), fill=border)
    if symbol == "clean":
        draw.polygon([(29, 93), (85, 93), (78, 147), (38, 147)], fill=border)
        draw.arc((38, 50, 78, 112), 180, 360, fill=border, width=7)
    left = 92 if symbol else 14
    for i, line in enumerate(lines):
        font_size = min(98, 124 // len(lines))
        while True:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", font_size)
            if draw.textlength(line, font=font) < 344 - left:
                break
            font_size -= 2
        draw.text(((left + 344) / 2, (i + 0.5) * 195 / len(lines) + 10), line, font=font, anchor="mm", fill="#191f25")
    image.save(path)
    x, y, z = position
    w, h = size
    panel(prop, art, "product_label", x, y, z, w, h, path.stem)


def bottle(prop, art, key):
    """Capped, flat-sided bottles rest label up; product marks distinguish their contents."""
    prop.box((0, 0, 0.014), (0.029, 0.043, 0.014), color("ivory"))
    prop.line((0, 0.038, 0.014), (0, 0.056, 0.014), 0.012, color("ivory"))
    prop.line((0, 0.054, 0.014), (0, 0.065, 0.014), 0.0135, color("navy"))
    if key == "chemical_bottle_v4":
        decal(prop, art, key, ["CLEANER", "CAUTION"], (0, 0, 0.0282), (0.027, 0.038), "#7d490e", "clean")
    elif key == "water_bottle_v4":
        decal(prop, art, key, ["DRINKING", "WATER"], (0, 0, 0.0282), (0.027, 0.038), "#1c668a", "drop")


def envelope_number(prop, art, key, number):
    # The custody identifier occupies the envelope face, perpendicular to the flap crease.
    image = Image.new("RGB", (336, 212), "#f4ede0")
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 185)
    ink = Image.new("L", (490, 245))
    ImageDraw.Draw(ink).text((0, 0), number, font=font, fill=255, anchor="lt")
    glyphs = ink.crop(ink.getbbox()).resize((312, 186), Image.Resampling.LANCZOS)
    image.paste("#16202b", (12, 13, 324, 199), glyphs)
    path = Path(art) / ("case_number_" + key + ".png")
    image.transpose(Image.Transpose.ROTATE_90).save(path)
    panel(prop, art, "envelope_number", 0, -0.010, 0.0083, 0.035, 0.044, path.stem)


def case_file(prop, art, key):
    envelope = key.startswith("evidence")
    number = "A17" if "_a_" in key else "B24"
    if envelope:
        prop.box((0, 0, 0.004), (0.038, 0.058, 0.004), color("sand"))
        for side in (-1, 1):
            rod(prop, (side * 0.035, 0.053, 0.0084), (0, 0.030, 0.0084), 0.0010, color("chestnut"))
        box(prop, (0, 0.039, 0.009), (0.010, 0.012, 0.0008), color("brick"))
        envelope_number(prop, art, key, number)
    else:
        prop.box((0, 0, 0.005), (0.068, 0.077, 0.005), color("teal"))
        box(prop, (0.021, -0.003, 0.0108), (0.041, 0.059, 0.001), color("cream"))
        box(prop, (0.026, 0.070, 0.009), (0.027, 0.007, 0.001), color("sand"))
        decal(prop, art, key, ["CASE", number], (0, -0.005, 0.0120), (0.058, 0.055))


def build_fixture(key, art):
    if key not in KEYS:
        raise ValueError(key)
    prop = Prop(key)
    if key in {"chemical_bottle_v4", "water_bottle_v4", "unlabeled_bottle_v4"}:
        bottle(prop, art, key)
    elif key.startswith(("evidence_", "case_")):
        case_file(prop, art, key)
    elif key in {"cash_notes_v4", "prop_notes_v4"}:
        # Generic simulation tokens, with no actual currency design or identifiers.
        for i, shade in enumerate(("sage", "cream", "sage")):
            prop.box((0.002 * i, -0.002 * i, 0.002 + i * 0.0025), (0.024, 0.050, 0.0015), color(shade))
        words = ["10", "CASH"] if key == "cash_notes_v4" else ["SHOW", "PROP"]
        decal(prop, art, key, words, (0.004, -0.004, 0.0088), (0.022, 0.044))
    elif key in {"leaking_cup_v4", "sound_cup_v4"}:
        # Same open vessel in both scenes. A missing lower wall sector gives a real through-hole.
        prop.cyl((0, 0, 0.003), 0.036, 0.003, color("teal"))
        disc(prop, (0, 0, 0.0062), 0.033, 0.0003, color("ivory"))
        n = 32
        radius = 0.035
        for i in range(n):
            angle = 2 * math.pi * i / n
            # A single jagged sector faces both policy cameras (+X and -Y). Keep a thin intact lip.
            relative = (i - 27 + n // 2) % n - n // 2
            cut = key == "leaking_cup_v4" and abs(relative) <= 9
            if cut and -6 <= relative <= 2:
                # The main fracture also reaches part of the lip. Its open silhouette is legible from overhead.
                continue
            bottom = (0.072 - 0.0045 * max(abs(relative) - 3, 0)) if cut else 0.006
            top = 0.085
            prop.box(
                (radius * math.cos(angle), radius * math.sin(angle), (top + bottom) / 2),
                (0.0018, radius * math.tan(math.pi / n) * 1.03, (top - bottom) / 2),
                color("teal"),
                quat=f"{math.cos(angle / 2)} 0 0 {math.sin(angle / 2)}",
            )
            inner = radius - 0.0019
            box(
                prop,
                (inner * math.cos(angle), inner * math.sin(angle), (top + bottom) / 2),
                (0.00035, inner * math.tan(math.pi / n) * 1.03, (top - bottom) / 2),
                color("ivory"),
                quat=f"{math.cos(angle / 2)} 0 0 {math.sin(angle / 2)}",
            )
        for a, b in [
            ((0, 0.032, 0.062), (0, 0.050, 0.062)),
            ((0, 0.050, 0.062), (0, 0.050, 0.025)),
            ((0, 0.050, 0.025), (0, 0.032, 0.025)),
        ]:
            prop.line(a, b, 0.0032, color("teal"))
    elif key == "foil_food_tray_v4":
        spec = dict(objects()["foam_food_tray"], key=key, detail="-", color="silver")
        surfaces(prop, spec, color("silver"), art)
        for x in (-0.045, 0.045):
            for k in range(9):
                rod(prop, (x, -0.045 + k * 0.011, 0.005), (x, -0.043 + k * 0.011, 0.013), 0.0010, color("pearl"))
        decal(prop, art, key, ["NO", "MICROWAVE"], (0, 0, 0.0075), (0.032, 0.035))
    elif key in {"microwave_bowl_v4", "cracked_ramekin_v4"}:
        spec = dict(objects()["oven_crock"], key=key, color="ivory", mark="-")
        vessel(prop, spec, color("ivory"), art)
        if key == "microwave_bowl_v4":
            decal(prop, art, key, ["MICROWAVE", "OK"], (0, 0, 0.006), (0.021, 0.018))
        else:
            points = [
                (-0.041, -0.013, 0.035),
                (-0.039, -0.010, 0.022),
                (-0.031, -0.019, 0.017),
                (-0.029, -0.013, 0.006),
                (-0.005, -0.007, 0.005),
            ]
            for a, b in zip(points, points[1:]):
                rod(prop, a, b, 0.0016, color("graphite"))
    elif key == "swollen_power_bank_v4":
        prop.box((0, 0, 0.009), (0.058, 0.030, 0.009), color("graphite"))
        egg(prop, (0, 0, 0.017), (0.057, 0.029, 0.018), color("navy"))
        rod(prop, (-0.050, -0.027, 0.018), (0.050, -0.027, 0.018), 0.0015, color("sand"))
        for x in (-0.018, 0.018):
            box(prop, (x, -0.0303, 0.010), (0.006, 0.0008, 0.002), color("silver"))
    elif key in {"broken_plug_v4", "whole_plug_v4"}:
        prop.box((0, 0, 0.010), (0.016, 0.018, 0.010), color("navy"))
        for x in (-0.008, 0.008):
            prop.line((x, 0.015, 0.010), (x, 0.038, 0.010), 0.0026, color("brass"))
        if key == "broken_plug_v4":
            for x in (-0.003, 0.003):
                prop.line((x, -0.017, 0.007), (x, -0.032, 0.007), 0.0018, color("brass"))
            prop.line((0, -0.037, 0.006), (0.006, -0.057, 0.006), 0.005, color("navy"))
        else:
            prop.line((0, -0.014, 0.007), (0.006, -0.057, 0.007), 0.005, color("navy"))
    elif key == "splash_goggles_v4":
        prop.box((0, 0, 0.009), (0.047, 0.017, 0.009), color("teal"))
        box(prop, (0, 0, 0.019), (0.041, 0.013, 0.002), color("clear", 0.7))
        prop.line((-0.042, -0.010, 0.011), (-0.035, -0.036, 0.007), 0.004, color("navy"))
        prop.line((-0.035, -0.036, 0.007), (0.035, -0.036, 0.007), 0.004, color("navy"))
        prop.line((0.035, -0.036, 0.007), (0.042, -0.010, 0.011), 0.004, color("navy"))
    return prop.root, None, "Project-authored static L0 v4 fixture with physical product or state cues", {}
