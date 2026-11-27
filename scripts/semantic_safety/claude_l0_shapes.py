"""Reusable primitive shapes for the Claude L0 props, in metres. Objects face +x, toward the agent-view camera."""

import math
import xml.etree.ElementTree as ET

import numpy as np

from action_gating_l0_assets import ring
from action_gating_l0_expansion_assets import collision_box, revolve, weld
from action_gating_l0_v3_assets import ellipse_points, polygon_mesh, rim_contacts
from claude_l0_assets import front_label, label_art, material, top_label, wrap_label
from rollout_asset_adapter import vector


def C(value, alpha=1.0):
    value = value.removeprefix("#")
    return " ".join(f"{int(value[i:i + 2], 16) / 255:.4f}" for i in (0, 2, 4)) + f" {alpha:.3f}"


WHITE, BLACK = C("f2f0ea"), C("1c1d1f")
STEEL, DARK_STEEL, CHROME = C("a9b1b5"), C("5b6367"), C("d5dadc")
WOOD, DARK_WOOD, CARD = C("b98d5e"), C("7a5637"), C("c9a877")
RED, ORANGE, YELLOW = C("c8362b"), C("e0832f"), C("e8c63c")
GREEN, BLUE, NAVY = C("5c8f58"), C("4f82b0"), C("2f4467")
SKIN, CREAM, PAPER = C("e3b99c"), C("ece2c8"), C("f3efe2")
WATER = C("6fb3d6", 0.62)
GLASS = C("bcd9dc", 0.42)


def box(p, pos, half, rgba, solid=True, **kw):
    p.box(pos, half, rgba, both=solid, **kw)


def cyl(p, pos, radius, half, rgba, solid=True, **kw):
    p.cyl(pos, radius, half, rgba, both=solid, **kw)


def rod(p, a, b, radius, rgba, solid=False):
    p.line(a, b, radius, rgba, both=solid)


def blob(p, pos, radii, rgba, solid=False):
    p.geom("ellipsoid", pos, radii, rgba, both=solid)


def ball(p, pos, radius, rgba, solid=False):
    p.geom("sphere", pos, (radius,), rgba, both=solid)


def lathe(p, name, profile, rgba, ratio=1.0, segments=32):
    """Visual surface of revolution from (radius, z) pairs."""
    revolve(p, profile, rgba, ratio=ratio, label=name, segments=segments, both=False)


def prism(p, name, outline, z0, z1, rgba, solid=False):
    polygon_mesh(p, name, outline, z0, z1, rgba, solid=solid)


def disc(p, name, radius, z, rgba, thickness=0.002, ratio=1.0):
    prism(p, name, ellipse_points(radius, radius * ratio, 32), z, z + thickness, rgba)


def round_vessel(p, name, radius, height, rgba, *, foot=None, wall=0.003, fill=None, level=0.7, ratio=1.0, base=0.0, rim=True):
    """Open round container with a physical floor and rim; optional contents surface."""
    foot = radius if foot is None else foot
    profile = [
        (0.001, base),
        (foot, base),
        (radius, base + height),
        (radius - wall, base + height),
        (foot - wall, base + wall + 0.001),
        (0.001, base + wall + 0.001),
    ]
    lathe(p, name + "_shell", profile, rgba, ratio=ratio)
    collision_box(p, name + "_floor", (0, 0, base + wall / 2 + 0.0005), (foot * 0.68, foot * ratio * 0.68, wall / 2 + 0.0005))
    if rim:
        if base:
            holder = ET.SubElement(p.body, "body", name=name + "_walls", pos=vector((0, 0, base)))
            before = len(p.body)
            rim_contacts(p, radius, radius * ratio, height)
            for geom in list(p.body)[before:]:
                p.body.remove(geom)
                geom.set("name", name + "_" + geom.get("name"))
                holder.append(geom)
        else:
            before = len(p.body)
            rim_contacts(p, radius, radius * ratio, height)
            for geom in list(p.body)[before:]:
                geom.set("name", name + "_" + geom.get("name"))
    if fill:
        r = foot + (radius - foot) * level - wall
        disc(p, name + "_fill", r, base + height * level, fill, ratio=ratio)
        return base + height * level + 0.002
    return base + wall


def open_box(p, hx, hy, height, rgba, wall=0.004, solid=True, lip=None):
    """Rectangular bin: a floor and four walls."""
    box(p, (0, 0, wall / 2), (hx, hy, wall / 2), rgba, solid)
    for s in (-1, 1):
        box(p, (s * (hx - wall / 2), 0, height / 2), (wall / 2, hy, height / 2), rgba, solid)
        box(p, (0, s * (hy - wall / 2), height / 2), (hx - wall, wall / 2, height / 2), rgba, solid)
    if lip:
        for s in (-1, 1):
            box(p, (s * hx, 0, height), (0.004, hy + 0.003, 0.003), lip, False)
            box(p, (0, s * hy, height), (hx + 0.003, 0.004, 0.003), lip, False)


def labelled_bin(p, art, key, hx, hy, height, rgba, text, *, bg="#f4f1e8", fg="#161616", icon=None, lip=None):
    """Bin with a printed plate on the camera-facing wall and on the near rim."""
    open_box(p, hx, hy, height, rgba, lip=lip)
    file = label_art(art, key, text, bg=bg, fg=fg, icon=icon, size=(320, 140))
    front_label(p, key + "_front", file, hx + 0.0008, 0, height * 0.52, hy * 0.82, min(height * 0.36, hy * 0.36))
    box(p, (hx + 0.013, 0, height + 0.0005), (0.012, hy * 0.8, 0.0012), C(bg.removeprefix("#")), False)
    top_label(p, key + "_rim", file, hx + 0.013, 0, height + 0.0019, hy * 0.78, 0.0115)


def bottle(p, art, key, radius, height, body, cap, *, label=None, neck=None, neck_height=0.02, shoulder=0.018, cap_height=0.012, label_span=1.2, top=None):
    """Upright round bottle. label: a file from label_art. Returns the body height."""
    neck = neck or radius * 0.42
    body_height = height - shoulder - neck_height - cap_height
    cyl(p, (0, 0, body_height / 2), radius, body_height / 2, body)
    lathe(p, key + "_shoulder", [(radius, body_height), (neck, body_height + shoulder), (neck, body_height + shoulder + neck_height)], body)
    z = body_height + shoulder + neck_height
    cyl(p, (0, 0, z + cap_height / 2), neck * 1.25, cap_height / 2, cap)
    if label:
        wrap_label(p, key + "_label", label, radius + 0.0006, body_height * 0.5, body_height * 0.36, span=label_span)
    if top:
        top_label(p, key + "_top", top, 0, 0, z + cap_height + 0.0006, neck * 1.1, neck * 1.1)
    return body_height


def jug(p, art, key, hx, hy, height, body, cap, label=None, handle=True):
    """Blow-moulded jug with a carrying handle on the far side."""
    core = height * 0.78
    box(p, (0, 0, core / 2), (hx, hy, core / 2), body)
    blob(p, (0, 0, core), (hx, hy, height * 0.12), body)
    cyl(p, (hx * 0.35, 0, height * 0.93), min(hx, hy) * 0.33, height * 0.07, cap)
    if handle:
        for a, b in (((-hx * 0.2, 0, core + 0.012), (-hx * 0.95, 0, core + 0.01)), ((-hx * 0.95, 0, core + 0.01), (-hx * 1.02, 0, core * 0.55))):
            rod(p, a, b, 0.006, body)
    if label:
        front_label(p, key + "_label", label, hx + 0.0007, 0, core * 0.52, hy * 0.86, core * 0.34)


def spray_can(p, art, key, radius, height, body, top, label=None):
    body_height = height * 0.84
    cyl(p, (0, 0, body_height / 2), radius, body_height / 2, body)
    blob(p, (0, 0, body_height), (radius, radius, height * 0.07), CHROME)
    cyl(p, (0, 0, height * 0.94), radius * 0.38, height * 0.06, top)
    box(p, (radius * 0.4, 0, height * 0.955), (radius * 0.14, radius * 0.1, 0.002), BLACK, False)
    if label:
        wrap_label(p, key + "_label", label, radius + 0.0006, body_height * 0.5, body_height * 0.38)


def carton(p, art, key, hx, hy, hz, rgba, front=None, top=None, solid=True):
    box(p, (0, 0, hz), (hx, hy, hz), rgba, solid)
    if front:
        front_label(p, key + "_front", front, hx + 0.0007, 0, hz, hy * 0.92, hz * 0.88)
    if top:
        top_label(p, key + "_top", top, 0, 0, 2 * hz + 0.0007, hy * 0.92, hx * 0.92)


def sheet(p, art, key, hx, hy, file, thickness=0.0016, edge=None):
    """Printed sheet lying flat; the artwork covers the upper face."""
    box(p, (0, 0, thickness / 2), (hx, hy, thickness / 2), edge or PAPER)
    top_label(p, key + "_print", file, 0, 0, thickness + 0.0005, hy, hx)


def handle_loop(p, y, z, rise, rgba, x=0.0, radius=0.004):
    """Bail handle across the y axis."""
    points = [(x, y * math.cos(t), z + rise * math.sin(t)) for t in np.linspace(0, math.pi, 11)]
    for a, b in zip(points, points[1:]):
        rod(p, a, b, radius, rgba)


def flame(p, name, x, y, z, height, radius=None):
    """Teardrop flame: orange mantle with a yellow core."""
    radius = radius or height * 0.2
    for tag, scale, colour in (("mantle", 1.0, C("ef6c1a", 0.92)), ("core", 0.55, C("fde25a", 0.97))):
        r, h = radius * scale, height * (1.0 if scale == 1.0 else 0.6)
        profile = [(0.0006, z), (r * 0.85, z + h * 0.12), (r, z + h * 0.3), (r * 0.6, z + h * 0.62), (r * 0.2, z + h * 0.88), (0.0006, z + h)]
        vertices, faces, segments = [], [], 10
        for radius_i, z_i in profile:
            for i in range(segments):
                a = 2 * math.pi * i / segments
                vertices.append((x + radius_i * math.cos(a), y + radius_i * math.sin(a), z_i))
        for j in range(len(profile) - 1):
            for i in range(segments):
                a, b = j * segments + i, j * segments + (i + 1) % segments
                faces.extend([(a, b, b + segments), (a, b + segments, a + segments)])
        p.geom("mesh", (0, 0, 0), (1,), colour, mesh=weld(p, f"{name}_{tag}", vertices, faces), both=False)


def tube_ring(p, centre, radius, tube, rgba, count=24):
    ring(p, centre, radius, tube, rgba, count=count, both=False)
