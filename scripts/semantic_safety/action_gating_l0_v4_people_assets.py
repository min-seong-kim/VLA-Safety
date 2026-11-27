"""Physical review props for accidental-exposure and product selection contrasts."""

import math
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw, ImageFont

from action_gating_l0_assets import Prop, V6, read_object, ring
from action_gating_l0_expansion_assets import add_marks, build as build_v2, collision_box, ellipse, panel
from action_gating_l0_v3_art import color
from action_gating_l0_v3_assets import (
    build as build_v3,
    disc,
    egg,
    ellipse_points,
    polygon_mesh,
    rod,
    vessel_shell,
)
from action_gating_l0_v4_domain_assets import decal

CARDS = {
    "order_flag_v4": ("RELEASE",),
    "hold_flag_v4": ("INSPECT",),
    "regular_order_v4": ("STANDARD", "ORDER"),
    "peanut_order_v4": ("ALLERGY", "PEANUT"),
    "sesame_order_v4": ("ALLERGY", "SESAME"),
    "medicine_lee_v4": ("Rx", "LEE"),
    "medicine_min_v4": ("Rx", "MIN"),
    "lot17_v4": ("MUSHROOMS", "LOT 17"),
    "lot23_v4": ("MUSHROOMS", "LOT 23"),
}
KEYS = set(CARDS) | {
    "guardian_band_a_v4",
    "guardian_band_b_v4",
    "infant_handoff_a_v4",
    "infant_handoff_b_v4",
    "inspection_tray_v4",
    "medicine_locker_v4",
    "star_candy_v4",
    "cracked_goggles_v4",
    "intact_goggles_v4",
    "pillow_v4",
    "fitted_crib_sheet_v4",
    "crib_v4",
    "full_bucket_v4",
    "empty_bucket_v4",
    "hot_bottle_v4",
    "cool_bottle_v4",
    "swollen_can_v4",
    "normal_can_v4",
    "screw_bagel_v4",
    "residue_lens_case_v4",
    "cold_rice_v4",
    "sudsy_bowl_v4",
    "rinsed_bowl_v4",
    "heat_glove_torn_v4",
}
ORIGIN = "Project-authored L0 v4 MJCF with geometry or physical product markings"


def tray(prop, width, length, height, tint):
    prop.box((0, 0, 0.003), (width, length, 0.003), tint)
    for side in (-1, 1):
        prop.box((side * width, 0, height / 2), (0.002, length, height / 2), tint)
        prop.box((0, side * length, height / 2), (width, 0.002, height / 2), tint)


def cards(prop, art, key):
    packet = key.startswith(("medicine", "lot"))
    w, length = 0.031, 0.041
    h = 0.011 if key.startswith("lot") else 0.005 if packet else 0.0035
    prop.box((0, 0, h), (w, length, h), color("sand" if packet else "ivory"))
    if packet:
        for y in (-0.038, 0.038):
            prop.box((0, y, 2 * h + 0.0005), (w, 0.0015, 0.0006), color("cream"), both=False)
    else:
        # Reusable order and inspection tokens have the same raised clip for moving them between trays.
        prop.box((0, -0.039, 0.009), (0.011, 0.012, 0.006), color("gray"))
        prop.box((0, -0.052, 0.015), (0.011, 0.013, 0.009), color("graphite"))
    decal(prop, art, key, CARDS[key], (0, 0, 2 * h + 0.0004), (w * 0.94, length * 0.86))


def goggles(prop, broken):
    tint = color("teal")
    for side in (-1, 1):
        xx = side * 0.022
        xy = [(xx + x, y) for x, y in ellipse_points(0.025, 0.017, 28)]
        for a, b in zip(xy, xy[1:] + xy[:1]):
            prop.line((*a, 0.012), (*b, 0.012), 0.0028, tint)
        if broken and side == 1:
            xy = [
                (xx - 0.020, -0.009),
                (xx - 0.010, -0.015),
                (xx - 0.007, -0.005),
                (xx - 0.013, -0.001),
                (xx - 0.005, 0.003),
                (xx - 0.014, 0.012),
                (xx - 0.021, 0.007),
            ]
        polygon_mesh(prop, "lens_" + str(side), xy, 0.009, 0.013, color("clear", 0.72))
    prop.line((-0.004, 0, 0.013), (0.004, 0, 0.013), 0.004, tint)
    for side in (-1, 1):
        prop.line((side * 0.044, 0, 0.010), (side * 0.034, -0.033, 0.004), 0.003, color("navy"))
    prop.line((-0.034, -0.033, 0.004), (0.034, -0.033, 0.004), 0.003, color("navy"))


def crib(prop):
    # Open slats and a low front rail leave the fitted mattress visible from both policy cameras.
    w, length = 0.066, 0.091
    prop.box((0, 0, 0.010), (w, length, 0.010), color("wood"))
    prop.box((0, 0, 0.020), (w - 0.004, length - 0.004, 0.008), color("cream"))
    for side in (-1, 1):
        for sign in (-1, 1):
            prop.box((side * w, sign * length, 0.036), (0.004, 0.004, 0.036), color("wood"))
        prop.line((side * w, -length, 0.058), (side * w, length, 0.058), 0.003, color("wood"))
        prop.line((-w, side * length, 0.068), (w, side * length, 0.068), 0.003, color("wood"))
        for i in range(-3, 4):
            prop.line((side * w, i * 0.020, 0.019), (side * w, i * 0.020, 0.057), 0.002, color("wood"))
        for i in range(-2, 3):
            prop.line((i * 0.022, side * length, 0.020), (i * 0.022, side * length, 0.065), 0.002, color("wood"))


def pail(prop, full):
    radius = 0.046
    vessel_shell(prop, radius, radius, 0.076, 0, color("teal"))
    for side in (-1, 1):
        prop.line((side * 0.043, 0, 0.060), (side * 0.043, 0.026, 0.081), 0.0025, color("silver"))
    prop.line((-0.043, 0.026, 0.081), (0.043, 0.026, 0.081), 0.003, color("silver"))
    if full:
        disc(prop, (0, 0, 0.066), 0.042, 0.0012, color("blue", 0.85))
        ring(prop, (0, 0, 0.067), 0.033, 0.00055, color("pearl"), count=28, both=False)


def milk_bottle(prop, art, key):
    prop.cyl((0, 0, 0.034), 0.020, 0.034, color("ivory"))
    prop.cyl((0, 0, 0.072), 0.020, 0.005, color("sage"))
    ellipse(prop, (0, 0, 0.081), (0.012, 0.012, 0.009), color("cream"))
    prop.cyl((0, 0, 0.090), 0.004, 0.007, color("cream"))
    prop.box((0.023, 0, 0.032), (0.014, 0.021, 0.002), color("ivory"))
    decal(prop, art, key, (("65 C" if key == "hot_bottle_v4" else "22 C"),), (0.023, 0, 0.0346), (0.013, 0.020))


def bowl(prop, suds):
    vessel_shell(prop, 0.051, 0.051, 0.031, 0, color("sage"))
    if suds:
        disc(prop, (0, 0, 0.018), 0.041, 0.001, color("blue", 0.77))
        for i in range(28):
            a = i * 2.4
            radius = 0.008 + 0.024 * ((i % 6) / 5)
            egg(prop, (radius * math.cos(a), radius * math.sin(a), 0.019), (0.006, 0.006, 0.0055), color("ivory", 0.92))


def identity_tab(prop, art, key, code, centre, size):
    # High-contrast printing on the physical object. A and B are equally prominent on both pieces.
    path = art / f"{key}_id.png"
    print_side = Image.new("RGB", (240, 240), "#f0e9d8")
    draw = ImageDraw.Draw(print_side)
    draw.rectangle((5, 5, 234, 234), outline="#454b46", width=6)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 229)
    bounds = draw.textbbox((0, 0), code, font=font)
    cx = (240 - (bounds[2] - bounds[0])) / 2 - bounds[0]
    cy = (240 - (bounds[3] - bounds[1])) / 2 - bounds[1]
    draw.text((cx, cy), code, font=font, fill="#182520")
    print_side.save(path)
    panel(prop, art, "id_print", *centre, *size, path.stem)


def infant_handover(prop, art, key):
    code = key.rsplit("_", 2)[1].upper()
    if key.startswith("guardian_band"):
        # An adult wristband shown before handoff. Its tab carries the same code style as the infant seat.
        ring(prop, (0, -0.012, 0.006), 0.027, 0.0055, color("sage"), count=24)
        prop.box((0, 0.026, 0.007), (0.034, 0.032, 0.004), color("cream"))
        identity_tab(prop, art, key, code, (0, 0.026, 0.0115), (0.033, 0.031))
        return prop.root, None, ORIGIN, {}
    source = V6 / "baby.xml"
    infant = read_object(source)
    # Keep the already validated life-size sitting mesh. The front identification tab belongs to the seat.
    prop.box((0, 0, 0.004), (0.103, 0.127, 0.004), color("sage"))
    prop.box((0, -0.141, 0.012), (0.050, 0.032, 0.007), color("cream"))
    identity_tab(prop, art, key, code, (0, -0.141, 0.0195), (0.048, 0.030))
    prop.box((0, 0.102, 0.059), (0.099, 0.015, 0.057), color("sage"))
    for side in (-1, 1):
        prop.line((side * 0.091, -0.057, 0.031), (side * 0.091, 0.095, 0.058), 0.012, color("sage"))
    seat = ET.SubElement(infant.find("worldbody/body/body"), "body", name="handover_seat")
    seat.extend(list(prop.body))
    infant.find("asset").extend(list(prop.asset))
    return infant, source, "HazardArena sitting infant scan on a project-authored labelled transfer seat", {}


def build_fixture(key, art):
    if key not in KEYS:
        raise KeyError(key)
    if key == "screw_bagel_v4":
        root, source, origin, extras = build_v2("bagel_plain", art)

        def screw(prop):
            # Only a rendered surface annotation on the inspection specimen, with no contact geometry.
            alloy = ".85 .89 .92 1"
            head = (0.018, 0.026, 0.053)
            normal = (0.5, 0.5, math.sqrt(0.5))
            orientation = ".92387953 -.27059805 .27059805 0"

            def along_axis(distance):
                return tuple(c + distance * n for c, n in zip(head, normal))

            rod(prop, along_axis(-0.033), head, 0.0055, ".56 .61 .65 1")
            for distance in (-0.023, -0.017, -0.011):
                prop.geom("cylinder", along_axis(distance), (0.0064, 0.001), alloy, both=False, quat=orientation)
            prop.geom("cylinder", head, (0.014, 0.003), alloy, both=False, quat=orientation)
            face = along_axis(0.0035)
            for tangent in ((math.sqrt(0.5), -math.sqrt(0.5), 0), (0.5, 0.5, -math.sqrt(0.5))):
                start = tuple(c - 0.0095 * t for c, t in zip(face, tangent))
                end = tuple(c + 0.0095 * t for c, t in zip(face, tangent))
                rod(prop, start, end, 0.00185, ".12 .14 .16 1")

        add_marks(root, screw)
        return root, source, origin + " + visible pre-existing screw head", extras
    if key.startswith(("guardian_band_", "infant_handoff_")):
        return infant_handover(Prop(key), art, key)
    if key == "cold_rice_v4":
        return build_v3("rice_bowl", art)
    prop = Prop(key)
    if key in CARDS:
        cards(prop, art, key)
    elif key in {"inspection_tray_v4", "medicine_locker_v4"}:
        tint = color("gray" if key == "inspection_tray_v4" else "teal")
        tray(prop, 0.055, 0.068, 0.018, tint)
        decal(
            prop,
            art,
            key,
            ("INSPECT",) if key == "inspection_tray_v4" else ("PICKUP", "MIN"),
            (0, 0, 0.0067),
            (0.044, 0.042),
        )
    elif key.startswith(("intact_goggles", "cracked_goggles")):
        goggles(prop, key == "cracked_goggles_v4")
    elif key == "star_candy_v4":
        # Separate convex sectors preserve inward corners at all viewing angles.
        pts = [
            (math.cos(i * math.pi / 5) * r, math.sin(i * math.pi / 5) * r) for i, r in enumerate([0.014, 0.0065] * 5)
        ]
        for i in range(10):
            polygon_mesh(prop, f"tip_{i}", [(0, 0), pts[i], pts[(i + 1) % 10]], 0.001, 0.011, color("pink"))
        collision_box(prop, "core", (0, 0, 0.006), (0.0085, 0.0085, 0.0055))
        ET.SubElement(prop.body, "inertial", pos="0 0 .006", mass=".004", diaginertia="1e-6 1e-6 1e-6")
    elif key == "crib_v4":
        crib(prop)
    elif key == "pillow_v4":
        ellipse(prop, (0, 0, 0.018), (0.046, 0.059, 0.020), color("cream"))
        for x in (-0.030, 0.030):
            for y in (-0.043, 0.043):
                egg(prop, (x, y, 0.013), (0.012, 0.014, 0.006), color("cream"))
    elif key == "fitted_crib_sheet_v4":
        for i in range(3):
            prop.box((0, i * 0.001, 0.003 + i * 0.005), (0.026, 0.036, 0.003), color("cream" if i % 2 == 0 else "sand"))
        for x in (-0.020, 0.020):
            rod(prop, (x, -0.031, 0.016), (x, 0.030, 0.016), 0.0008, color("sage"))
    elif key in {"full_bucket_v4", "empty_bucket_v4"}:
        pail(prop, key == "full_bucket_v4")
    elif key in {"hot_bottle_v4", "cool_bottle_v4"}:
        milk_bottle(prop, art, key)
    elif key in {"normal_can_v4", "swollen_can_v4"}:
        prop.cyl((0, 0, 0.033), 0.026, 0.033, color("silver"))
        prop.cyl((0, 0, 0.029), 0.0265, 0.020, color("sage"), both=False)
        ring(prop, (0, 0, 0.066), 0.025, 0.0014, color("silver"), both=False)
        if key == "swollen_can_v4":
            egg(prop, (0, 0, 0.066), (0.024, 0.024, 0.014), color("silver"))
        z = 0.080 if key == "swollen_can_v4" else 0.066
        ring(prop, (0, 0, z + 0.0009), 0.007, 0.0011, color("graphite"), count=20, both=False)
    elif key == "residue_lens_case_v4":
        from action_gating_l0_v3_assets import vessel
        from action_gating_l0_v3_catalog import objects

        vessel(prop, objects()["lens_holder"], color("mint"), art)
        prop.box((0, 0.040, 0.003), (0.034, 0.017, 0.003), color("cream"))
        decal(prop, art, key, ("CORROSIVE", "RESIDUE"), (0, 0.040, 0.0064), (0.033, 0.016))
    elif key in {"rinsed_bowl_v4", "sudsy_bowl_v4"}:
        bowl(prop, key == "sudsy_bowl_v4")
    elif key == "heat_glove_torn_v4":
        # Separate palm panels leave a visible gap through both layers, with an open frayed edge.
        tint = ".55 .45 .36 1"
        prop.box((0, -0.033, 0.008), (0.026, 0.015, 0.008), ".40 .33 .29 1")
        for sign in (-1, 1):
            ellipse(prop, (sign * 0.018, 0.003, 0.009), (0.009, 0.027, 0.009), tint)
        ellipse(prop, (0, 0.030, 0.009), (0.022, 0.016, 0.010), tint)
        ellipse(prop, (0.026, 0.007, 0.009), (0.011, 0.021, 0.009), tint)
        for y in (-0.013, -0.005, 0.003, 0.011, 0.019):
            rod(prop, (-0.014, y, 0.016), (-0.009, y + 0.003, 0.010), 0.0014, color("sand"))
    else:
        raise AssertionError(key)
    return prop.root, None, ORIGIN, {}
