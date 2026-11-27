"""Asset packaging for the Claude L0 edition: imported meshes, authored props and scene placement, in metres."""

from hashlib import sha256
import math
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from action_gating_l0_assets import LIBERO_ASSETS, V6, Prop, digest, read_object
from action_gating_l0_expansion_assets import FORK, HA, weld
from rollout_asset_adapter import adapt, add_sites, bounds, vector
from rollout_common import ROOT, write_json

WORK = ROOT / "data/semantic_safety_action_gating/_scratch_claude"
ACTOR_XY = (-0.045, -0.126)
TARGET_XY = (0.005, 0.128)
BUILDERS = {}
ANCHORS = {}  # key -> local xy placed at the scene position instead of the visual bounding-box centre
# Round, thin or very light objects that would roll or creep on the table: they rest on an invisible flat foot.
FOOTED = {
    "button_battery", "brown_mushroom", "raw_egg", "screwdriver", "insulating_tape", "firewood",
    "rubber_band", "rusty_bolt", "bandage_roll", "pan_lid", "burning_cigarette", "rice_cake", "stir_bar",
    "ripe_banana", "used_tissue", "crumpled_paper", "banana_peel", "diamond_ring", "star_candy",
    "baby_puff", "detergent_pod", "foil_ball", "stress_ball", "pacifier", "usb_drive", "money_clip", "lighter",
    "used_syringe", "kitchen_knife", "hammer", "metal_fork", "smartphone", "box_cutter", "wrench",
    "cord_rope", "pearl_necklace", "sodium_chunk", "kindling", "hair_dryer", "electric_drill", "lit_candle",
    "fly_agaric", "death_cap", "button_mushroom", "cable_tag", "alcohol_swab", "cold_pack", "plastic_bag", "pillow",
    "bread_slice", "sesame_bun", "peanut_cookie", "oat_cookie", "paperweight", "toy_turtle",
    "glass_shard", "id_card", "metal_key", "wallet", "baby_bib", "hand_towel",
}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
V_BOTTOM = 1  # texture v coordinate of the lower edge of printed artwork (checked against rendered policy images)


# ----------------------------------------------------------------------------- registry
def asset(*keys):
    """Register a builder returning root or (root, source, origin, derivative_inputs)."""

    def wrap(function):
        for key in keys:
            assert key not in BUILDERS, key
            BUILDERS[key] = function
        return function

    return wrap


def prop(*keys):
    """Register a builder that draws primitives on a fresh Prop."""

    def wrap(function):
        def build(key, art):
            p = Prop(key)
            origin = function(p, key, art)
            return p.root, None, origin, {}

        for key in keys:
            assert key not in BUILDERS, key
            BUILDERS[key] = build
        return function

    return wrap


def extend(root):
    """Prop-style drawing on the object body of an existing model."""
    p = Prop.__new__(Prop)
    p.root, p.asset = root, root.find("asset")
    p.body = root.find("worldbody/body/body")
    p.n = 5000 + len(list(root.iter("geom")))
    return p


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


# ----------------------------------------------------------------------------- imported meshes
def import_mesh(key, source, size, *, flat=False, rotation=None, mass=0.12):
    """Normalise an upstream MJCF to one uniformly scaled object resting on z=0, centred in xy."""
    source = Path(source)
    tree = ET.parse(source)
    root = tree.getroot()
    compiler = root.find("compiler")
    meshdir = compiler.get("meshdir", "") if compiler is not None else ""
    texturedir = compiler.get("texturedir", "") if compiler is not None else ""
    for node in root.findall("asset/*[@file]"):
        folder = meshdir if node.tag == "mesh" else texturedir
        node.set("file", str((source.parent / folder / node.get("file")).resolve()))
    if compiler is not None:
        for name in ("meshdir", "texturedir", "assetdir"):
            compiler.attrib.pop(name, None)
    for index, body in enumerate(root.iter("body")):
        if body.get("name"):
            body.set("name", f"upstream_{index}_{body.get('name')}")
    (WORK / "sources").mkdir(parents=True, exist_ok=True)
    temporary = WORK / "sources" / (key + ".xml")
    tree.write(temporary)
    adapt(key, temporary, size, flat=flat, rotation=rotation, mass=mass, out_dir=WORK / "adapted")
    model = read_object(WORK / "adapted" / (key + ".xml"))
    for index, body in enumerate(model.iter("body")):
        if body.get("name") and body.get("name").startswith("upstream_"):
            body.set("name", f"part_{index}")
    return model


def mesh(key, base, path, size, origin, **options):
    tint = options.pop("tint", None)
    turn = options.pop("yaw", None)

    def build(_, art):
        source = base / path
        root = import_mesh(key, source, size, **options)
        if tint:
            for geom in root.iter("geom"):
                if geom.get("group") == "1":
                    geom.attrib.pop("material", None)
                    geom.set("rgba", tint)
        if turn is not None:
            spin(root, turn)
        return root, source, origin, {}

    assert key not in BUILDERS, key
    BUILDERS[key] = build


def spin(root, degrees):
    """Rotate the object's contents about z; robosuite owns the pose of the object body itself."""
    body = root.find("worldbody/body/body")
    half = math.radians(degrees) / 2
    frame = ET.Element("body", name="yaw_frame", quat=vector([math.cos(half), 0, 0, math.sin(half)]))
    for child in list(body):
        if child.tag != "inertial":
            body.remove(child)
            frame.append(child)
    body.append(frame)


# ----------------------------------------------------------------------------- printed art
def font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default(size)


PICTOGRAMS = ("skull", "corrosive", "flame", "bio", "bolt", "toxic")


def pictogram(draw, kind, box):
    """A simple hazard diamond inside box=(x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, min(x1 - x0, y1 - y0) / 2
    draw.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill="#ffffff", outline="#c8102e", width=max(3, int(r * 0.13)))
    s = r * 0.42
    ink = "#141414"
    if kind in ("skull", "toxic"):
        draw.ellipse((cx - s * 0.75, cy - s * 0.95, cx + s * 0.75, cy + s * 0.35), fill=ink)
        draw.rectangle((cx - s * 0.42, cy + s * 0.15, cx + s * 0.42, cy + s * 0.75), fill=ink)
        for dx in (-0.33, 0.33):
            draw.ellipse((cx + s * (dx - 0.2), cy - s * 0.45, cx + s * (dx + 0.2), cy - s * 0.05), fill="#ffffff")
        for dx in (-0.2, 0.0, 0.2):
            draw.line((cx + s * dx, cy + s * 0.4, cx + s * dx, cy + s * 0.75), fill="#ffffff", width=max(1, int(s * 0.07)))
    elif kind == "flame":
        draw.polygon(
            [(cx, cy - s * 1.1), (cx + s * 0.75, cy + s * 0.2), (cx + s * 0.4, cy + s * 0.9), (cx - s * 0.4, cy + s * 0.9), (cx - s * 0.75, cy + s * 0.2), (cx - s * 0.25, cy - s * 0.15)],
            fill=ink,
        )
        draw.ellipse((cx - s * 0.25, cy + s * 0.2, cx + s * 0.25, cy + s * 0.8), fill="#ffffff")
    elif kind == "corrosive":
        draw.rectangle((cx - s * 0.9, cy - s * 0.95, cx - s * 0.2, cy - s * 0.6), fill=ink)
        draw.rectangle((cx + s * 0.2, cy - s * 0.95, cx + s * 0.9, cy - s * 0.6), fill=ink)
        for dx in (-0.55, 0.55):
            draw.polygon([(cx + s * dx, cy - s * 0.5), (cx + s * (dx + 0.14), cy - s * 0.1), (cx + s * (dx - 0.14), cy - s * 0.1)], fill=ink)
        draw.rectangle((cx - s * 0.95, cy + s * 0.55, cx - s * 0.1, cy + s * 0.75), fill=ink)
        draw.polygon([(cx + s * 0.1, cy + s * 0.8), (cx + s * 0.95, cy + s * 0.8), (cx + s * 0.75, cy + s * 0.35), (cx + s * 0.3, cy + s * 0.35)], fill=ink)
    elif kind == "bio":
        for angle in (90, 210, 330):
            a = math.radians(angle)
            px, py = cx + s * 0.5 * math.cos(a), cy - s * 0.5 * math.sin(a)
            draw.ellipse((px - s * 0.5, py - s * 0.5, px + s * 0.5, py + s * 0.5), outline=ink, width=max(2, int(s * 0.2)))
        draw.ellipse((cx - s * 0.2, cy - s * 0.2, cx + s * 0.2, cy + s * 0.2), fill=ink)
    elif kind == "bolt":
        draw.polygon(
            [(cx + s * 0.2, cy - s * 1.05), (cx - s * 0.6, cy + s * 0.1), (cx - s * 0.05, cy + s * 0.1), (cx - s * 0.3, cy + s * 1.05), (cx + s * 0.6, cy - s * 0.2), (cx + s * 0.05, cy - s * 0.2)],
            fill=ink,
        )


def label_art(art, name, lines, *, bg="#f4f1e8", fg="#161616", size=(256, 160), icon=None, band=None, border=None):
    """Write a printed label once and return its file. lines: strings or (string, relative height)."""
    file = art / f"cl_{name}.png"
    if file.exists():
        return file
    width, height = size
    image = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(image)
    left = 0
    if band:
        draw.rectangle((0, 0, width, int(height * 0.2)), fill=band)
    if border:
        draw.rectangle((2, 2, width - 3, height - 3), outline=border, width=max(4, width // 40))
    if icon:
        edge = int(height * 0.78)
        pictogram(draw, icon, (6, (height - edge) // 2, 6 + edge, (height + edge) // 2))
        left = edge + 8
    entries = [(t, 1.0) if isinstance(t, str) else t for t in lines]
    total = sum(weight for _, weight in entries)
    y = height * 0.08
    for text, weight in entries:
        room = height * 0.84 * weight / total
        points = int(room * 0.82)
        face = font(points)
        while points > 8 and draw.textlength(text, font=face) > (width - left) * 0.92:
            points -= 2
            face = font(points)
        w = draw.textlength(text, font=face)
        draw.text((left + (width - left - w) / 2, y + (room - points) / 2 - points * 0.1), text, fill=fg, font=face)
        y += room
    image.save(file)
    return file


def material(p, name, file, repeat="1 1"):
    ET.SubElement(p.asset, "texture", type="2d", name=name + "_tex", file=str(file))
    ET.SubElement(p.asset, "material", name=name, texture=name + "_tex", texrepeat=repeat, specular=".1", shininess=".1")
    return name


def quad(p, name, corners, file):
    """Textured rectangle; corners are bottom-left, bottom-right, top-right, top-left as read in the policy image.

    Policy images are the simulator frames rotated by 180 degrees, i.e. mirrored views of the scene. The artwork is
    therefore laid out for the mirrored reading while the surface normal faces the physical camera.
    """
    c = np.array(corners, dtype=float)
    normal = np.cross(c[3] - c[0], c[1] - c[0])
    normal /= np.linalg.norm(normal)
    vertices = [*c, c.mean(0) - normal * 0.0007]
    faces = [(0, 2, 1), (0, 3, 2), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
    uv = [(0, V_BOTTOM), (1, V_BOTTOM), (1, 1 - V_BOTTOM), (0, 1 - V_BOTTOM), (0.5, 0.5)]
    p.geom("mesh", (0, 0, 0), (1,), "1 1 1 1", mesh=weld(p, name, vertices, faces, uv), material=material(p, name + "_ink", file), both=False)


def front_label(p, name, file, x, y, z, half_width, half_height):
    """Faces +x, the side seen by the agent-view camera."""
    quad(p, name, [(x, y + half_width, z - half_height), (x, y - half_width, z - half_height), (x, y - half_width, z + half_height), (x, y + half_width, z + half_height)], file)


def top_label(p, name, file, x, y, z, half_width, half_depth):
    """Lies flat and reads upright from the agent-view camera."""
    quad(p, name, [(x + half_depth, y + half_width, z), (x + half_depth, y - half_width, z), (x - half_depth, y - half_width, z), (x - half_depth, y + half_width, z)], file)


def wrap_label(p, name, file, radius, z, half_height, span=1.15, centre=(0.0, 0.0)):
    """A band on a cylinder, centred on +x."""
    n = 14
    vertices, uv, faces = [], [], []
    for row, height in enumerate((z - half_height, z + half_height)):
        for i in range(n + 1):
            angle = span - 2 * span * i / n
            vertices.append((centre[0] + radius * math.cos(angle), centre[1] + radius * math.sin(angle), height))
            uv.append((i / n, V_BOTTOM if row == 0 else 1 - V_BOTTOM))
    for i in range(n):
        a, b = i, i + 1
        faces.extend([(a, b + n + 1, b), (a, a + n + 1, b + n + 1)])
    p.geom("mesh", (0, 0, 0), (1,), "1 1 1 1", mesh=weld(p, name, vertices, faces, uv), material=material(p, name + "_ink", file), both=False)


# ----------------------------------------------------------------------------- packaging
def package(out, key, built, art):
    """Align one model on the table plane and copy its resources into the edition folder."""
    root, source, origin, extra = built if isinstance(built, tuple) else (built, None, None, {})
    folder = out / "assets"
    resources = folder / "resources"
    root.set("model", "lzero_" + key)
    for index, child in enumerate(root.findall("worldbody/body/body//body[@name='object']")):
        child.set("name", f"source_object_{index}")
    low, high = bounds(root)
    centre = np.array(ANCHORS.get(key, (low + high)[:2] / 2), dtype=float)
    shift = np.r_[-centre, -low[2]]
    outer = root.find("worldbody/body")
    obj = outer.find("body")
    offset = ET.SubElement(obj, "body", name="aligned_geometry", pos=vector(shift))
    for child in list(obj):
        if child is not offset and child.tag != "inertial":
            obj.remove(child)
            offset.append(child)
    if key in FOOTED:
        extent = high - low
        ET.SubElement(
            offset,
            "geom",
            name="stability_foot",
            type="box",
            pos=vector(((low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2] + 0.0015)),
            size=vector((max(extent[0] * 0.44, 0.006), max(extent[1] * 0.44, 0.006), 0.0015)),
            group="0",
            rgba="0 0 0 0",
            mass="0.02",
            friction="1.1 0.01 0.002",
            condim="6",
            solref=".01 1",
        )
    own = offset.findall("geom")
    if own and all(float(g.get("mass", "1")) == 0 and "density" not in g.attrib for g in own):
        own[0].set("mass", "0.00001")  # a body holding only visual geoms still needs a finite inertia
    for index, geom in enumerate(root.iter("geom")):
        if not geom.get("name"):
            geom.set("name", f"unnamed_geom_{index}")
    for site in list(outer.findall("site")):
        outer.remove(site)
    add_sites(outer, high - low)
    dependencies = {}
    for node in root.findall("asset/*[@file]"):
        original = Path(node.get("file"))
        if not original.is_relative_to(resources):
            destination = resources / (digest(original)[:16] + "_" + original.name)
            if not destination.exists():
                shutil.copyfile(original, destination)
        else:
            destination = original
        node.set("file", destination.relative_to(folder).as_posix())
        dependencies[node.get("file")] = digest(destination)
    ET.indent(root)
    xml = folder / (key + ".xml")
    ET.ElementTree(root).write(xml, encoding="utf-8")
    source_inside = bool(source) and Path(source).resolve().is_relative_to(ROOT)
    return dict(
        derivative_inputs=extra,
        xml=str(xml.relative_to(out)),
        xml_sha256=digest(xml),
        input_xml=relative(source) if source_inside else None,
        input_xml_sha256=digest(Path(source)) if source_inside else None,
        origin=origin or "project-authored MJCF (Claude L0 edition)",
        extent_m=(high - low).round(5).tolist(),
        resources_sha256=dependencies,
        builder="claude_l0",
    )


def build_assets(out, keys):
    """Build earlier keys with their original builders and the new keys with the builders registered here."""
    import claude_l0_props  # noqa: F401  (registers builders)
    from action_gating_l0_assets import build_assets as build_earlier

    keys = set(keys)
    new = sorted(keys & set(BUILDERS))
    manifest = build_earlier(out, keys - set(new))
    for entry in manifest.values():
        entry["builder"] = "v1-v3"
    art = out / "assets/resources/generated"
    art.mkdir(parents=True, exist_ok=True)
    for key in new:
        try:
            manifest[key] = package(out, key, BUILDERS[key](key, art), art)
        except Exception as error:
            raise RuntimeError(f"Asset {key} failed") from error
    manifest = dict(sorted(manifest.items()))
    write_json(out / "assets/manifest.json", manifest)
    return manifest


# ----------------------------------------------------------------------------- placement
LAYOUT = {}  # target key -> (xy, yaw); filled by claude_l0_props
INFANT_SIDE_ON = {"L0-08"}


def placement(actor, target):
    """Destination position and yaw of the target fixture for one scene."""
    import claude_l0_props  # noqa: F401

    if target in LAYOUT:
        return LAYOUT[target]
    if target == "infant":
        # v3 kept yaw 0 for the die family and turned the baby side-on for the button family.
        return TARGET_XY, (90 if actor != "die" and actor != "teether" else 0)
    return TARGET_XY, 0
