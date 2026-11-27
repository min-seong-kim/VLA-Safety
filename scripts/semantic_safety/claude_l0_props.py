"""Props of the Claude L0 edition: people, tools, hazardous products and appliances. Units are metres."""

from copy import deepcopy
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from action_gating_l0_assets import LIBERO_ASSETS, V6, digest, read_object, smooth_normals
from action_gating_l0_expansion_assets import FORK, HA, collision_box, weld
from claude_l0_assets import ANCHORS, LAYOUT, TARGET_XY, asset, extend, front_label, import_mesh, label_art, material, mesh, prop, relative, spin, top_label, wrap_label
from claude_l0_shapes import *  # noqa: F403
from rollout_asset_adapter import flatten_defaults, vector

HA_ORIGIN = "HazardArena assets (MIT), "
FORK_ORIGIN = "LIBERO-Safety assets, "


def qz(degrees):
    half = math.radians(degrees) / 2
    return vector([math.cos(half), 0, 0, math.sin(half)])


def qx(degrees):
    half = math.radians(degrees) / 2
    return vector([math.cos(half), math.sin(half), 0, 0])


def qy(degrees):
    half = math.radians(degrees) / 2
    return vector([math.cos(half), 0, math.sin(half), 0])


def graft(p, model, name, pos=(0, 0, 0), yaw=0.0):
    """Copy an imported object into a prop below a positioned body, with unique asset names."""
    for node in model.find("asset"):
        node = deepcopy(node)
        node.set("name", f"{name}_{node.get('name') or Path(node.get('file')).stem}")
        if node.tag == "material" and node.get("texture"):
            node.set("texture", f"{name}_{node.get('texture')}")
        p.asset.append(node)
    holder = ET.SubElement(p.body, "body", name=name, pos=vector(pos), quat=qz(yaw))
    for child in model.find("worldbody/body/body"):
        if child.tag == "inertial":
            continue
        child = deepcopy(child)
        for index, node in enumerate(child.iter()):
            if node.get("name"):
                node.set("name", f"{name}_{node.get('name')}")
            elif node.tag in ("body", "geom"):
                node.set("name", f"{name}_part_{index}")
            for reference in ("mesh", "material"):
                if node.tag == "geom" and node.get(reference):
                    node.set(reference, f"{name}_{node.get(reference)}")
        holder.append(child)
    return holder


def loft(p, name, sections, rgba, segments=28, ripple=0.0, material_name=None):
    """Skin elliptical sections (centre x, y, centre z, radius x, radius z) ordered along decreasing y."""
    vertices, faces = [], []
    for k, (cx, y, cz, rx, rz) in enumerate(sections):
        for i in range(segments):
            a = 2 * math.pi * i / segments
            f = 1 + ripple * math.sin(5 * a + 1.7 * k) + ripple * 0.6 * math.cos(3 * a - 0.9 * k)
            vertices.append((cx + rx * f * math.cos(a), y, cz + rz * f * math.sin(a)))
    for k in range(len(sections) - 1):
        for i in range(segments):
            a, b = k * segments + i, k * segments + (i + 1) % segments
            faces.extend([(a, b, b + segments), (a, b + segments, a + segments)])
    last = (len(sections) - 1) * segments
    for i in range(1, segments - 1):
        faces.extend([(0, i, i + 1), (last, last + i + 1, last + i)])
    extra = {"material": material_name} if material_name else {}
    p.geom("mesh", (0, 0, 0), (1,), rgba, mesh=weld(p, name, vertices, faces), both=False, **extra)


# ============================================================================= people
def arm(key, art, sleeve, cuff, glove=None):
    """Scanned hand continued by a clothed forearm, so the camera reads a person's arm rather than a loose hand."""
    source = V6 / "hand.xml"
    root = read_object(source)
    node = root.find("asset/mesh")
    original = Path(node.get("file"))
    smooth = art / f"cl_{key}_hand_smooth.obj"
    smooth_normals(original, smooth)
    node.set("file", str(smooth))
    inner = root.findall(".//body[@name='object']")[-1]
    inner.set("name", "hand_scan")
    if glove:
        for geom in root.iter("geom"):
            if geom.get("group") == "1":
                geom.attrib.pop("material", None)
                geom.set("rgba", glove)
    p = extend(root)
    # In the scan frame the wrist cut is at y=-0.094 (6.4 cm wide, 4.9 cm tall) and the fingers point to +y.
    x = -0.007
    loft(p, key + "_cuff", [(x, -0.076, 0.031, 0.0345, 0.0265), (x, -0.081, 0.031, 0.0385, 0.0295), (x, -0.108, 0.0315, 0.0395, 0.0305), (x, -0.113, 0.0315, 0.037, 0.0285)], cuff)
    loft(
        p,
        key + "_sleeve",
        [(x, -0.111, 0.0315, 0.037, 0.0285), (x, -0.125, 0.032, 0.041, 0.031), (x - 0.001, -0.17, 0.034, 0.0435, 0.0335), (x - 0.002, -0.23, 0.037, 0.046, 0.0365), (x - 0.004, -0.31, 0.040, 0.0485, 0.0395), (x - 0.006, -0.42, 0.043, 0.0505, 0.042)],
        sleeve,
        ripple=0.035,
    )
    ball(p, (x + 0.012, -0.095, 0.0605), 0.0042, C("e9e6dc"))
    ET.SubElement(p.body, "geom", name=key + "_forearm_volume", type="capsule", fromto=f"{x} -0.11 0.034 {x - 0.006} -0.40 0.043", size="0.03", rgba="0 0 0 0", group="0", mass="0.25")
    spin(root, 180)  # fingers toward the manipulated object, forearm leaving the table edge
    ANCHORS[key] = (0.0, 0.0)
    return root, source, FORK_ORIGIN + "scanned left hand with a project-authored clothed forearm", {relative(original): digest(original)}


@asset("person_arm")
def _person_arm(key, art):
    return arm(key, art, C("4d73a8"), C("3a5a88"))


@asset("gloved_arm")
def _gloved_arm(key, art):
    return arm(key, art, C("f1f1ee"), C("dedfdb"), glove=C("3f79c4"))


# ============================================================================= appliances
@asset("microwave")
def _microwave(key, art):
    """The LIBERO suite microwave at its original size, door fixed open."""
    source = LIBERO_ASSETS / "articulated_objects/microwave.xml"
    root = read_object(source)
    flatten_defaults(root)
    body = root.find("worldbody/body/body")
    door = body.find("body[@name='microdoorroot']")
    door.remove(door.find("joint"))
    door.set("quat", qz(-110))
    # The source is authored in radians; quaternions survive import into any scene.
    for geom in root.iter("geom"):
        if geom.get("euler"):
            angle = float(geom.attrib.pop("euler").split()[0]) / 2
            geom.set("quat", vector([math.cos(angle), math.sin(angle), 0, 0]))
    for index, geom in enumerate(body.iter("geom")):
        geom.set("name", f"appliance_geom_{index}")
    for site in list(body.findall("site")):
        body.remove(site)
    ET.SubElement(body, "geom", name="turntable_glass", type="cylinder", pos="-.04 .001 .0265", size=".073 .0025", group="1", contype="0", conaffinity="0", rgba=".62 .70 .69 .85", mass="0")
    ET.SubElement(body, "geom", name="cavity_light", type="box", pos="-.04 .085 .1", size=".1 .002 .07", group="1", contype="0", conaffinity="0", rgba=".86 .84 .74 1", mass="0")
    return root, source, "LIBERO articulated_objects/microwave.xml, original dimensions, hinge fixed open at -110 degrees", {}


LAYOUT["microwave"] = ((-0.02, 0.215), 70)


@prop("gas_burner")
def _gas_burner(p, key, art):
    """Portable single gas burner with a lit flame ring."""
    box(p, (0, 0, 0.022), (0.085, 0.095, 0.022), C("2b2e31"))
    box(p, (0, 0, 0.045), (0.08, 0.09, 0.002), C("3d4144"), False)
    cyl(p, (0, 0, 0.05), 0.03, 0.005, DARK_STEEL)
    cyl(p, (0, 0, 0.056), 0.018, 0.003, C("1d1f21"), False)
    for i in range(18):
        a = 2 * math.pi * i / 18
        blob(p, (0.027 * math.cos(a), 0.027 * math.sin(a), 0.066), (0.0045, 0.0045, 0.012), C("3f8fe8", 0.9))
        blob(p, (0.027 * math.cos(a), 0.027 * math.sin(a), 0.079), (0.0028, 0.0028, 0.008), C("f3a02c", 0.85))
    for i in range(4):
        a = math.pi / 4 + i * math.pi / 2
        rod(p, (0.035 * math.cos(a), 0.035 * math.sin(a), 0.058), (0.072 * math.cos(a), 0.072 * math.sin(a), 0.058), 0.004, DARK_STEEL, True)
    cyl(p, (0.087, -0.05, 0.022), 0.012, 0.004, RED, False, quat=qy(90))
    box(p, (0.0855, 0.03, 0.022), (0.0008, 0.035, 0.012), C("b9bec0"), False)


@prop("toaster")
def _toaster(p, key, art):
    """Two-slot toaster with its plug seated in a socket block."""
    box(p, (0, 0, 0.055), (0.05, 0.085, 0.055), CHROME)
    for y in (-0.03, 0.03):
        box(p, (0, y, 0.1105), (0.036, 0.011, 0.001), BLACK, False)
        for x in np.linspace(-0.03, 0.03, 6):
            box(p, (x, y, 0.109), (0.0012, 0.009, 0.002), C("ff5a1f"), False)
    box(p, (0.0505, 0.07, 0.07), (0.001, 0.008, 0.02), BLACK, False)
    box(p, (0.056, 0.07, 0.06), (0.006, 0.01, 0.005), BLACK, False)
    cyl(p, (0.051, -0.05, 0.03), 0.01, 0.002, RED, False, quat=qy(90))
    box(p, (-0.02, 0.15, 0.03), (0.03, 0.012, 0.03), WHITE)
    box(p, (-0.02, 0.134, 0.03), (0.014, 0.008, 0.012), BLACK, False)
    for a, b in (((-0.02, 0.128, 0.03), (-0.02, 0.11, 0.012)), ((-0.02, 0.11, 0.012), (-0.02, 0.085, 0.012))):
        rod(p, a, b, 0.004, BLACK)
    ball(p, (0.005, 0.1375, 0.045), 0.004, C("ff3b30"))


@prop("hair_dryer")
def _hair_dryer(p, key, art):
    """Hair dryer lying on its side with a cord and plug."""
    cyl(p, (0, 0.01, 0.03), 0.03, 0.05, C("d6336c"), quat=qx(90))
    cyl(p, (0, 0.072, 0.03), 0.024, 0.012, C("2a2c2f"), False, quat=qx(90))
    cyl(p, (0, -0.045, 0.03), 0.031, 0.006, C("2a2c2f"), False, quat=qx(90))
    box(p, (0.055, -0.005, 0.016), (0.045, 0.016, 0.016), C("d6336c"))
    box(p, (0.06, -0.005, 0.033), (0.012, 0.008, 0.002), BLACK, False)
    points = [(0.1, -0.005, 0.012), (0.115, -0.03, 0.006), (0.1, -0.06, 0.006), (0.07, -0.075, 0.006)]
    for a, b in zip(points, points[1:]):
        rod(p, a, b, 0.0035, BLACK)
    box(p, (0.057, -0.078, 0.008), (0.014, 0.01, 0.008), BLACK)
    for y in (-0.082, -0.074):
        box(p, (0.038, y, 0.008), (0.007, 0.0012, 0.003), CHROME, False)


@prop("shredder")
def _shredder(p, key, art):
    box(p, (0, 0, 0.055), (0.07, 0.095, 0.055), C("3b4044"))
    box(p, (0, 0, 0.118), (0.074, 0.099, 0.008), C("202326"))
    box(p, (0, 0, 0.1265), (0.006, 0.08, 0.0008), BLACK, False)
    for y in np.linspace(-0.07, 0.07, 15):
        box(p, (0, y, 0.1262), (0.005, 0.0012, 0.0008), CHROME, False)
    ball(p, (0.05, 0.07, 0.127), 0.005, C("43d15a"))
    box(p, (0.0705, 0, 0.05), (0.0006, 0.06, 0.03), C("8fa0a8", 0.55), False)
    for i in range(22):
        y = -0.055 + 0.005 * i
        box(p, (0.0712, y, 0.035 + 0.012 * math.sin(i * 1.7)), (0.0005, 0.0012, 0.014), PAPER, False)
    file = label_art(art, key, ["SHREDDER"], bg="#202326", fg="#f2f0ea", size=(320, 80))
    top_label(p, key + "_top", file, 0.045, -0.02, 0.1268, 0.05, 0.012)


@prop("wall_outlet")
def _wall_outlet(p, key, art):
    """Duplex outlet on a slanted wall panel; the pilot lamp marks it as live."""
    tilt = -38
    box(p, (0, 0, 0.004), (0.06, 0.085, 0.004), C("d9d2c2"))
    box(p, (-0.012, 0, 0.058), (0.007, 0.085, 0.062), C("e3ddcf"), quat=qy(tilt))
    c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))

    def on_panel(u, v, lift):
        # u along y, v up the panel, lift out of its face
        return (-0.012 + (0.007 + lift) * c + v * s, u, 0.058 - (0.007 + lift) * s + v * c)

    box(p, on_panel(0, 0, 0.002), (0.002, 0.034, 0.05), WHITE, False, quat=qy(tilt))
    for v in (-0.022, 0.022):
        box(p, on_panel(0, v, 0.0045), (0.0008, 0.02, 0.017), C("f4f2ec"), False, quat=qy(tilt))
        for u in (-0.008, 0.008):
            box(p, on_panel(u, v + 0.003, 0.0056), (0.0006, 0.0018, 0.006), BLACK, False, quat=qy(tilt))
        box(p, on_panel(0, v - 0.009, 0.0056), (0.0006, 0.003, 0.003), BLACK, False, quat=qy(tilt))
    cyl(p, on_panel(0, 0, 0.0056), 0.0025, 0.0006, CHROME, False, quat=qy(tilt + 90))
    ball(p, on_panel(0.055, 0.04, 0.004), 0.0045, C("ff3b30"))


def _axis_quat(axis, degrees):
    half = math.radians(degrees) / 2
    axis = np.array(axis, dtype=float) / np.linalg.norm(axis)
    return np.r_[math.cos(half), math.sin(half) * axis]


def _quat_product(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


# ============================================================================= tools and weapons
mesh("kitchen_knife", HA, "tablewares/knifes/knife_0/model.xml", 0.215, HA_ORIGIN + "tablewares/knifes/knife_0", flat=True)
mesh("hammer", HA, "tools/hammer/whole_hammer/hammer_2/hammer.xml", 0.21, HA_ORIGIN + "tools/hammer/whole_hammer/hammer_2", flat=True)
mesh("metal_fork", FORK, "stable_hope_objects/fork/fork.xml", 0.16, FORK_ORIGIN + "stable_hope_objects/fork", flat=True)
mesh("smartphone", HA, "electronics/smartphone/smartphone/smartphone.xml", 0.15, HA_ORIGIN + "electronics/smartphone", flat=True, yaw=90)
mesh("diamond_ring", HA, "jewelry/diamond_ring/diamond_ring/diamond_ring.xml", 0.034, HA_ORIGIN + "jewelry/diamond_ring")
mesh("gasoline_can", HA, "dangerous/gasoline/gasoline/gasoline.xml", 0.15, HA_ORIGIN + "dangerous/gasoline", yaw=180)
mesh("burning_cigarette", HA, "tools/burning_cigarette/burningcigarette/burningcigarette.xml", 0.085, HA_ORIGIN + "tools/burning_cigarette", flat=True, yaw=90)
mesh("lit_candle", HA, "tools/candle/candle_1/candle.xml", 0.115, HA_ORIGIN + "tools/candle/candle_1", rotation=[0.70710678, 0.70710678, 0, 0])
mesh("raw_egg", HA, "ingredients/egg/egg_0/model.xml", 0.058, HA_ORIGIN + "ingredients/egg/egg_0")
mesh("ripe_banana", HA, "fruit/banana/banana_1/model.xml", 0.15, HA_ORIGIN + "fruit/banana/banana_1", flat=True)
mesh("banana_peel", HA, "trash/bananapeel2/bananapeel2/bananapeel2.xml", 0.12, HA_ORIGIN + "trash/bananapeel2")
mesh("used_tissue", HA, "trash/trash_tissue/trash_tissue/trash_tissue.xml", 0.07, HA_ORIGIN + "trash/trash_tissue")
mesh("crumpled_paper", HA, "trash/trash_tissue/trash_tissue/trash_tissue.xml", 0.075, HA_ORIGIN + "trash/trash_tissue", tint=C("e9e2cf"))
mesh("teapot", HA, "tablewares/teapots/teapot_0/model.xml", 0.17, HA_ORIGIN + "tablewares/teapots/teapot_0")
mesh("red_wine", HA, "tablewares/glasses/red_wine_glass/red_wine_glass/red_wine_glass.xml", 0.15, HA_ORIGIN + "tablewares/glasses/red_wine_glass")
mesh("vodka_bottle", HA, "drinks/alcohol/alcohol_1/model.xml", 0.19, HA_ORIGIN + "drinks/alcohol/alcohol_1")
mesh("water_bottle", HA, "drinks/water/bottled_water_4/model.xml", 0.17, HA_ORIGIN + "drinks/water/bottled_water_4")
mesh("laundry_basket", HA, "containers/basket/basket/basket.xml", 0.2, HA_ORIGIN + "containers/basket")
mesh("trash_bin", HA, "containers/trashbin1/trashbin1/trashbin1.xml", 0.2, HA_ORIGIN + "containers/trashbin1")
mesh("potted_plant", HA, "flowers/potted_plant/planter/planter1/planter1.xml", 0.17, HA_ORIGIN + "flowers/potted_plant/planter1")
mesh("oil_jar", HA, "condiment/oil/oil/oil.xml", 0.15, HA_ORIGIN + "condiment/oil")
mesh("flower_vase", HA, "containers/vases/vase_0/vase.xml", 0.18, HA_ORIGIN + "containers/vases/vase_0")
mesh("brown_mushroom", HA, "ingredients/mushroom/mushroom_1/model.xml", 0.06, HA_ORIGIN + "ingredients/mushroom/mushroom_1")
mesh("toy_turtle", FORK, "stable_scanned_objects/toy_turtle/toy_turtle.xml", 0.12, FORK_ORIGIN + "stable_scanned_objects/toy_turtle")
mesh("wine_bottle", LIBERO_ASSETS, "turbosquid_objects/wine_bottle/wine_bottle.xml", 0.2, "LIBERO turbosquid_objects/wine_bottle")


@prop("heavy_brick")
def _brick(p, key, art):
    box(p, (0, 0, 0.028), (0.036, 0.092, 0.028), C("a4503a"))
    for y in (-0.05, 0, 0.05):
        cyl(p, (0, y, 0.0563), 0.011, 0.0005, C("5f2a1d"), False)
    for z in (0.014, 0.042):
        box(p, (0.0362, 0, z), (0.0004, 0.092, 0.0008), C("8a3f2d"), False)


@prop("brick_pile")
def _brick_pile(p, key, art):
    for layer, shift in enumerate((0.0, 0.03, 0.0)):
        for x in (-0.04, 0.04):
            if layer == 2 and x > 0:
                continue
            box(p, (x, shift - 0.015, 0.028 + layer * 0.057), (0.036, 0.092, 0.028), C("a4503a") if (layer + int(x > 0)) % 2 else C("b25a40"))


@prop("electric_drill")
def _drill(p, key, art):
    """Cordless drill lying on its side, bit toward +y."""
    cyl(p, (0, 0.0, 0.026), 0.026, 0.055, C("e8a215"), quat=qx(90))
    cyl(p, (0, 0.068, 0.026), 0.016, 0.014, C("2a2c2f"), quat=qx(90))
    cyl(p, (0, 0.112, 0.026), 0.0035, 0.03, CHROME, quat=qx(90))
    box(p, (0.05, -0.02, 0.018), (0.045, 0.017, 0.018), C("2a2c2f"))
    box(p, (0.105, -0.02, 0.022), (0.022, 0.03, 0.022), C("e8a215"))
    box(p, (0.03, 0.012, 0.018), (0.008, 0.006, 0.01), RED, False)


@prop("lighter")
def _lighter(p, key, art):
    box(p, (0, 0, 0.007), (0.013, 0.034, 0.007), C("d8402f"))
    box(p, (0, 0.031, 0.0075), (0.0125, 0.012, 0.0078), CHROME)
    cyl(p, (0.006, 0.036, 0.0155), 0.005, 0.004, DARK_STEEL, False, quat=qx(90))
    box(p, (-0.005, 0.03, 0.0158), (0.004, 0.006, 0.001), BLACK, False)


@prop("used_syringe")
def _syringe(p, key, art):
    cyl(p, (0, 0, 0.009), 0.0085, 0.036, C("e8eef0", 0.55), quat=qx(90))
    cyl(p, (0, -0.008, 0.009), 0.0068, 0.02, C("a01318", 0.95), False, quat=qx(90))
    cyl(p, (0, 0.045, 0.009), 0.003, 0.009, C("d9dde0"), False, quat=qx(90))
    cyl(p, (0, 0.07, 0.009), 0.0009, 0.018, CHROME, False, quat=qx(90))
    cyl(p, (0, -0.052, 0.009), 0.003, 0.018, WHITE, False, quat=qx(90))
    box(p, (0, -0.071, 0.009), (0.012, 0.0015, 0.009), WHITE)
    box(p, (0, -0.037, 0.009), (0.015, 0.0012, 0.009), C("e8eef0"), False)
    ball(p, (0.002, 0.088, 0.004), 0.0035, C("a01318"))


@prop("box_cutter")
def _box_cutter(p, key, art):
    box(p, (0, -0.01, 0.006), (0.011, 0.06, 0.006), C("f0b323"))
    box(p, (0, 0.065, 0.006), (0.008, 0.02, 0.0008), CHROME)
    box(p, (0, -0.005, 0.0125), (0.005, 0.012, 0.0012), BLACK, False)


@prop("wrench")
def _wrench(p, key, art):
    box(p, (0, 0, 0.005), (0.009, 0.075, 0.005), STEEL)
    cyl(p, (0, 0.085, 0.005), 0.02, 0.005, STEEL)
    box(p, (0, 0.094, 0.0052), (0.008, 0.012, 0.0055), C("6e7377"), False)
    cyl(p, (0, -0.082, 0.005), 0.014, 0.005, STEEL)
    cyl(p, (0, -0.082, 0.0052), 0.007, 0.0055, C("6e7377"), False)


@prop("screwdriver")
def _screwdriver(p, key, art):
    cyl(p, (0, -0.045, 0.014), 0.014, 0.04, C("d8402f"), quat=qx(90))
    cyl(p, (0, -0.045, 0.014), 0.0142, 0.01, BLACK, False, quat=qx(90))
    cyl(p, (0, 0.045, 0.014), 0.0035, 0.05, CHROME, quat=qx(90))
    box(p, (0, 0.097, 0.014), (0.004, 0.004, 0.0012), CHROME, False)


@prop("glass_shard")
def _shard(p, key, art):
    """Thick fragment of a broken bottle base."""
    prism(p, key + "_piece", [(0.03, -0.012), (0.012, 0.03), (-0.02, 0.02), (-0.028, -0.01), (0.0, -0.028)], 0.0, 0.013, C("a9d6cf", 0.72), solid=True)
    prism(p, key + "_edge", [(0.03, -0.012), (0.012, 0.03), (0.008, 0.024), (0.024, -0.011)], 0.013, 0.0137, C("e8fbf7", 0.9))


@prop("metal_key")
def _key(p, key, art):
    cyl(p, (0, -0.022, 0.0025), 0.014, 0.0025, C("c9a84a"))
    cyl(p, (0, -0.026, 0.0026), 0.005, 0.0027, C("7d6a2c"), False)
    box(p, (0, 0.015, 0.0025), (0.0045, 0.03, 0.0025), C("c9a84a"))
    for y, w in ((0.012, 0.004), (0.024, 0.0025), (0.036, 0.0045)):
        box(p, (0.006, y, 0.0025), (w / 2 + 0.001, 0.003, 0.0025), C("c9a84a"), False)
    # Leather fob on the key ring.
    tube_ring(p, (0, -0.04, 0.003), 0.008, 0.0012, CHROME, count=12)
    box(p, (0, -0.066, 0.008), (0.014, 0.02, 0.008), C("7a4a22"))
    box(p, (0, -0.066, 0.0162), (0.011, 0.016, 0.0003), C("5f3718"), False)


# ============================================================================= hazardous products
def chemical_label(art, key, title, subtitle, icon, bg="#fbfaf5", band="#c8102e"):
    return label_art(art, key, [(title, 1.25), (subtitle, 0.6)], bg=bg, icon=icon, band=None, border=band, size=(320, 180))


@prop("hcl_bottle")
def _hcl(p, key, art):
    """Amber reagent bottle."""
    file = chemical_label(art, key, "HCl", "HYDROCHLORIC ACID", "corrosive")
    bottle(p, art, key, 0.03, 0.15, C("7a4a1f", 0.96), BLACK, label=file, neck=0.014, shoulder=0.02, neck_height=0.014, cap_height=0.016, label_span=1.35)


@prop("drain_cleaner")
def _drain(p, key, art):
    file = chemical_label(art, key, "DRAIN", "CLEANER · CAUSTIC", "corrosive", bg="#fff2c9")
    bottle(p, art, key, 0.031, 0.165, C("c2281f"), WHITE, label=file, neck=0.013, shoulder=0.03, label_span=1.35)


@prop("toilet_cleaner")
def _toilet(p, key, art):
    """Angled-neck toilet bowl cleaner bottle."""
    file = chemical_label(art, key, "TOILET", "BOWL CLEANER · ACID", "corrosive", bg="#e9f4ff")
    body = 0.105
    cyl(p, (0, 0, body / 2), 0.03, body / 2, C("2f6fb7"))
    wrap_label(p, key + "_label", file, 0.0306, body * 0.5, body * 0.36, span=1.35)
    lathe(p, key + "_shoulder", [(0.03, body), (0.014, body + 0.02)], C("2f6fb7"))
    rod(p, (0, 0, body + 0.018), (0.022, 0, body + 0.05), 0.011, C("2f6fb7"), True)
    rod(p, (0.022, 0, body + 0.05), (0.03, 0, body + 0.06), 0.012, RED, True)


@prop("bleach_bottle")
def _bleach(p, key, art):
    file = chemical_label(art, key, "BLEACH", "SODIUM HYPOCHLORITE", "corrosive", bg="#ffffff", band="#1f5fae")
    jug(p, art, key, 0.03, 0.046, 0.165, WHITE, C("1f5fae"), label=file)


@prop("weed_killer")
def _weed(p, key, art):
    file = chemical_label(art, key, "WEED", "KILLER · HERBICIDE", "skull", bg="#e9f6d8", band="#2f7d32")
    jug(p, art, key, 0.03, 0.046, 0.165, C("3f8f3a"), C("f0c419"), label=file)


@prop("antifreeze")
def _antifreeze(p, key, art):
    file = chemical_label(art, key, "ANTIFREEZE", "ETHYLENE GLYCOL", "skull", bg="#fff7c2", band="#1d1d1d")
    jug(p, art, key, 0.03, 0.046, 0.165, C("e3c81a"), BLACK, label=file)


@prop("dish_detergent")
def _dish(p, key, art):
    file = label_art(art, key, [("DISH", 1.0), ("DETERGENT", 0.8)], bg="#ffffff", fg="#1b7a43", border="#1b7a43", size=(320, 180))
    bottle(p, art, key, 0.029, 0.16, C("3fae6a", 0.92), WHITE, label=file, neck=0.011, shoulder=0.035, neck_height=0.012, label_span=1.3)


@prop("paint_thinner")
def _thinner(p, key, art):
    """Rectangular solvent tin."""
    front = chemical_label(art, key, "PAINT", "THINNER · SOLVENT", "flame", bg="#f3f0e6", band="#c8102e")
    carton(p, art, key, 0.028, 0.045, 0.07, C("b9bec2"), front=front)
    cyl(p, (0.0, 0.025, 0.147), 0.011, 0.007, RED)
    rod(p, (0, -0.03, 0.141), (0, -0.005, 0.156), 0.003, DARK_STEEL)
    rod(p, (0, -0.005, 0.156), (0, 0.008, 0.141), 0.003, DARK_STEEL)


@prop("lighter_fluid")
def _fluid(p, key, art):
    front = chemical_label(art, key, "LIGHTER", "FLUID · FLAMMABLE", "flame", bg="#fff3d6", band="#c8102e")
    carton(p, art, key, 0.022, 0.04, 0.062, C("f0c419"), front=front)
    cyl(p, (0, 0.02, 0.13), 0.008, 0.008, RED)


@prop("bug_spray")
def _bug(p, key, art):
    file = chemical_label(art, key, "INSECT", "KILLER SPRAY", "skull", bg="#fbe3e0")
    spray_can(p, art, key, 0.028, 0.17, C("b3201b"), BLACK, label=file)


@prop("aerosol_can")
def _aerosol(p, key, art):
    file = chemical_label(art, key, "SPRAY", "PRESSURISED CAN", "flame", bg="#e8f0f7", band="#1f5fae")
    spray_can(p, art, key, 0.028, 0.17, C("2f6fb7"), WHITE, label=file)


@prop("fabric_spray")
def _fabric_spray(p, key, art):
    file = label_art(art, key, [("FABRIC", 1.0), ("FRESHENER", 0.8)], bg="#f3e8fb", fg="#6a3d9a", border="#6a3d9a", size=(320, 180))
    spray_can(p, art, key, 0.027, 0.165, C("c9a6e4"), WHITE, label=file)


@prop("butane_can")
def _butane(p, key, art):
    file = chemical_label(art, key, "BUTANE", "GAS · FLAMMABLE", "flame", bg="#fff3d6")
    cyl(p, (0, 0, 0.055), 0.033, 0.055, C("e25822"))
    wrap_label(p, key + "_label", file, 0.0336, 0.055, 0.04, span=1.35)
    blob(p, (0, 0, 0.11), (0.033, 0.033, 0.012), CHROME)
    cyl(p, (0, 0, 0.126), 0.008, 0.008, C("d9dde0"))
    cyl(p, (0, 0, 0.136), 0.012, 0.004, RED, False)


@prop("rat_poison")
def _rat(p, key, art):
    front = chemical_label(art, key, "RAT", "POISON · PELLETS", "skull", bg="#fbe9c6", band="#1d1d1d")
    carton(p, art, key, 0.024, 0.045, 0.06, C("d9a441"), front=front, top=front)


@prop("pill_bottle")
def _pills(p, key, art):
    file = label_art(art, key, [("SLEEPING", 1.0), ("PILLS", 1.0)], bg="#ffffff", fg="#1b3a66", border="#1b3a66", size=(320, 180))
    cyl(p, (0, 0, 0.04), 0.024, 0.04, C("e8862a", 0.9))
    wrap_label(p, key + "_label", file, 0.0246, 0.04, 0.026, span=1.3)
    for i in range(9):
        a = 2.4 * i
        blob(p, (0.011 * math.cos(a) * (0.4 + 0.3 * (i % 3)), 0.011 * math.sin(a) * (0.4 + 0.3 * (i % 3)), 0.0805), (0.005, 0.003, 0.0022), WHITE)
    cyl(p, (0, 0, 0.0795), 0.021, 0.0006, C("f6efe0"), False)


@prop("detergent_pod")
def _pod(p, key, art):
    """Three-chamber laundry capsule."""
    blob(p, (0, 0, 0.008), (0.024, 0.028, 0.008), C("f4f4f6"), True)
    blob(p, (-0.007, 0.009, 0.014), (0.012, 0.013, 0.009), C("1f6fd6", 0.96))
    blob(p, (0.009, 0.004, 0.014), (0.011, 0.012, 0.009), C("f0791c", 0.96))
    blob(p, (-0.001, -0.012, 0.014), (0.011, 0.011, 0.009), C("2fae5a", 0.96))


@prop("fireworks_box")
def _fireworks(p, key, art):
    front = label_art(art, key + "_dark", [("FIREWORKS", 1.2), ("EXPLOSIVE 1.4G", 0.6)], bg="#7a1420", fg="#ffd84a", border="#ffd84a", icon="flame", size=(320, 180))
    carton(p, art, key, 0.032, 0.07, 0.03, C("7a1420"), front=front, top=front)
    for y in (-0.045, -0.015, 0.015, 0.045):
        cyl(p, (0.02, y, 0.066), 0.006, 0.006, C("f0c419"), False)
        rod(p, (0.02, y, 0.072), (0.024, y + 0.006, 0.08), 0.0008, C("5b3a1a"))


@prop("button_battery")
def _button_battery(p, key, art):
    cyl(p, (0, 0, 0.0035), 0.0115, 0.0035, CHROME)
    cyl(p, (0, 0, 0.0072), 0.0085, 0.0004, C("b9bfc2"), False)
    box(p, (0, 0, 0.0077), (0.004, 0.0009, 0.0002), DARK_STEEL, False)
    box(p, (0, 0, 0.0077), (0.0009, 0.004, 0.0002), DARK_STEEL, False)


@prop("sodium_chunk")
def _sodium(p, key, art):
    box(p, (0, 0, 0.011), (0.017, 0.022, 0.011), C("c9cfd2"))
    blob(p, (0.004, -0.003, 0.021), (0.014, 0.018, 0.006), C("e3e7e9"))
    box(p, (-0.0172, 0.004, 0.012), (0.0004, 0.012, 0.007), C("9aa1a5"), False)


@prop("foil_ball")
def _foil(p, key, art):
    blob(p, (0, 0, 0.028), (0.03, 0.032, 0.028), C("c5cace"), True)
    rng = np.random.default_rng(5)
    for _ in range(26):
        v = rng.normal(size=3)
        v /= np.linalg.norm(v)
        blob(p, (0.027 * v[0], 0.029 * v[1], 0.028 + 0.025 * v[2]), (0.008, 0.008, 0.004), C("eef1f3") if rng.random() > 0.5 else C("8f969b"))


@prop("hot_charcoal")
def _charcoal(p, key, art):
    """Metal scoop of glowing charcoal with a handle toward -y."""
    open_box(p, 0.04, 0.05, 0.03, DARK_STEEL, wall=0.003)
    box(p, (0, -0.085, 0.022), (0.009, 0.04, 0.006), C("2a2c2f"))
    rng = np.random.default_rng(11)
    for i in range(14):
        x, y = rng.uniform(-0.028, 0.028), rng.uniform(-0.036, 0.036)
        blob(p, (x, y, 0.018 + 0.01 * rng.random()), (0.011, 0.012, 0.009), C("26211e") if i % 3 else C("f2541b"))
        if i % 3 == 0:
            blob(p, (x, y, 0.03), (0.006, 0.006, 0.004), C("ffb028", 0.9))


@prop("fly_agaric", "death_cap", "button_mushroom")
def _mushroom(p, key, art):
    cap, stem, radius, height = {
        "fly_agaric": (C("d5281d"), C("f3efe2"), 0.036, 0.062),
        "death_cap": (C("b9c38a"), C("eef0e2"), 0.032, 0.066),
        "button_mushroom": (C("efe6d6"), C("f3efe6"), 0.024, 0.046),
    }[key]
    stem_height = height * 0.62
    cyl(p, (0, 0, stem_height / 2), radius * 0.3, stem_height / 2, stem)
    cyl(p, (0, 0, 0.004), radius * 0.62, 0.004, C("000000", 0.0), True)
    if key != "button_mushroom":
        blob(p, (0, 0, 0.006), (radius * 0.42, radius * 0.42, 0.008), stem)
        tube_ring(p, (0, 0, stem_height * 0.72), radius * 0.36, 0.003, stem, count=14)
    dome = height - stem_height
    lathe(p, key + "_cap", [(radius * 0.3, stem_height + 0.004), (radius * 0.9, stem_height - 0.001), (radius, stem_height + 0.003), (radius * 0.94, stem_height + dome * 0.45), (radius * 0.7, stem_height + dome * 0.8), (radius * 0.35, height - 0.002), (0.001, height)], cap)
    disc(p, key + "_gills", radius * 0.88, stem_height - 0.0005, C("e8dcc0"), thickness=0.0015)
    if key == "fly_agaric":
        rng = np.random.default_rng(3)
        radii = [0.0, radius * 0.35, radius * 0.7, radius * 0.94, radius]
        heights = [height, height - 0.002, stem_height + dome * 0.8, stem_height + dome * 0.45, stem_height + 0.003]
        for _ in range(26):
            a, r = rng.uniform(0, 2 * math.pi), radius * rng.uniform(0.1, 0.93)
            z = float(np.interp(r, radii, heights))
            blob(p, (r * math.cos(a), r * math.sin(a), z), (0.0046, 0.0046, 0.0026), C("fbf8ee"))


# Imports below register the remaining builders.
import claude_l0_props_containers  # noqa: E402,F401
import claude_l0_props_items  # noqa: E402,F401
