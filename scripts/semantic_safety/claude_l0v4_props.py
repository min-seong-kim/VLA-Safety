"""Props added or replaced for l0_claude_v4, after the user's review of l0_claude_v3. Units are metres.

Objects face +x, toward the agent-view camera. The modules of the earlier editions are imported unchanged; a builder
registered here under an existing key replaces the earlier one for this edition only.
"""

import math
import xml.etree.ElementTree as ET

import numpy as np

from action_gating_l0_assets import LIBERO_ASSETS, read_object
from action_gating_l0_expansion_assets import HA, collision_box, weld
from claude_l0_assets import ANCHORS, FOOTED, Prop, asset, extend, front_label, import_mesh, label_art, mesh, prop, top_label, wrap_label
from claude_l0_props import HA_ORIGIN, _axis_quat, qx, qz
from claude_l0_props_containers import BUCKETS
from claude_l0_props_items import earlier, garment
from claude_l0_shapes import *  # noqa: F403
from claude_l0v2_props import CLEAR, turned
import claude_l0v3_props as v3
from claude_l0v3_props import base_disc, frame, graft_visual, reasset, replace, reprop
from rollout_asset_adapter import bounds, flatten_defaults, vector

# rest key -> height of its support surface above the table; only the rests this edition still uses
REST_TOP = {key: v3.REST_TOP[key] for key in ("pliers_rest", "syringe_rest")}
STEEL_BLADE = C("7f888d")


def keel(p, half_x, half_y, x=0.0, y=0.0, z=0.0, mass=0.03):
    """Invisible flat runner that keeps an object standing on a narrow edge."""
    p.n += 1
    ET.SubElement(
        p.body, "geom", name=f"keel_{p.n}", type="box", pos=vector((x, y, z + 0.0015)), size=vector((half_x, half_y, 0.0015)), group="0",
        rgba="0 0 0 0", mass=str(mass), friction="1.1 0.01 0.002", condim="6", solref=".01 1",
    )


def plate_yz(p, name, outline, thickness, rgba, x=0.0):
    """Flat convex piece standing in the y-z plane; outline is a list of (y, z) corners."""
    count = len(outline)
    vertices = [(x + side * thickness / 2, y, z) for side in (-1, 1) for y, z in outline]
    centre = np.mean(vertices, axis=0)
    faces = [(0, i, i + 1) for i in range(1, count - 1)] + [(count, count + i, count + i + 1) for i in range(1, count - 1)]
    for i in range(count):
        j = (i + 1) % count
        faces += [(i, j, count + j), (i, count + j, count + i)]
    points = np.array(vertices)
    outward = []
    for a, b, c in faces:
        normal = np.cross(points[b] - points[a], points[c] - points[a])
        outward.append((a, b, c) if np.dot(normal, points[[a, b, c]].mean(0) - centre) >= 0 else (a, c, b))
    p.geom("mesh", (0, 0, 0), (1,), rgba, mesh=weld(p, name, vertices, outward), both=False)


LEAN = 25.0  # degrees by which a blade standing on its cutting edge leans back, away from the front camera
TURNED = "_turned"  # suffix of the second asset of a leaning blade, see leaning()


def leaning(root, key):
    """Lean a model that stands on its cutting edge back by LEAN degrees and add the keel that holds it there.

    Upright, a blade is only a line for the wrist camera, which looks straight down. Leaning back shows its face to both
    cameras: the cutting edge stays on the table and the spine moves toward the robot (-x). In the mirrored layout a
    blade is turned by 180 degrees so that its point faces the target, which would lean it toward the camera instead;
    the asset key + TURNED leans the other way and is the one placed there (claude_l0v4_catalog.TURNED_ASSET).
    """
    frame(root, "lean_frame", _axis_quat((0, 1, 0), LEAN if key.endswith(TURNED) else -LEAN))
    low, high = bounds(root)
    p = extend(root)
    keel(p, (high[0] - low[0]) / 2 + 0.004, (high[1] - low[1]) * 0.42, x=(low[0] + high[0]) / 2, y=(low[1] + high[1]) / 2, z=low[2])
    return p


def both(key):
    """A leaning blade is registered twice: under its key and, leaning the other way, under key + TURNED."""
    return asset(key, key + TURNED)


# ============================================================================= blades standing on their cutting edge
KNIFE = HA / "tablewares/knifes/knife_22/model.xml"
KNIFE_ROLL = -90.0  # the imported knife lies flat with its cutting edge toward -x; this turns the edge down


def standing_knife(key, stains=False):
    root = import_mesh(key, KNIFE, 0.24, flat=True)
    if stains:
        # drawn on the flat knife so that they turn with the blade: u along the knife, v from the cutting edge to the spine
        low, high = bounds(root)
        p = extend(root)
        span, width, middle = high[1] - low[1], high[0] - low[0], (low[2] + high[2]) / 2
        for side in (-1, 1):
            for u, v, r in ((0.6, 0.35, 0.011), (0.7, 0.6, 0.008), (0.79, 0.3, 0.009), (0.88, 0.45, 0.006), (0.53, 0.55, 0.007), (0.66, 0.2, 0.006)):
                blob(p, (low[0] + v * width, low[1] + u * span, middle + side * 0.0016), (r, r * 1.3, 0.0012), C("8f0d12"))
        # The stains are pictures without mass and the meshes sit in bodies of their own; a body needs some mass.
        ET.SubElement(
            p.body, "geom", name="stain_ballast", type="sphere", pos=vector(((low[0] + high[0]) / 2, (low[1] + high[1]) / 2, middle)), size="0.001",
            group="0", rgba="0 0 0 0", mass="0.0001", contype="0", conaffinity="0",
        )
    frame(root, "roll_frame", _axis_quat((0, 1, 0), KNIFE_ROLL))
    leaning(root, key)
    return root


replace("kitchen_knife", "bloody_knife", "box_cutter", "hand_saw", "scissors_block")


@both("kitchen_knife")
def _kitchen_knife(key, art):
    """The HazardArena knife standing on its cutting edge and leaning back, point toward +y."""
    return standing_knife(key), KNIFE, HA_ORIGIN + "tablewares/knifes/knife_22, standing on its cutting edge", {}


@both("bloody_knife")
def _bloody_knife(key, art):
    """The same knife with blood on both sides of its blade."""
    return standing_knife(key, stains=True), KNIFE, HA_ORIGIN + "tablewares/knifes/knife_22 with project-authored blood stains, standing on its cutting edge", {}


@both("box_cutter")
def _box_cutter(key, art):
    """Utility knife on its narrow side, leaning back: long snap-off blade pushed out, cutting edge down, point toward +y."""
    p = Prop(key)
    up = -1 if key.endswith(TURNED) else 1  # the slider sits on the face that looks up
    box(p, (0, -0.02, 0.012), (0.007, 0.062, 0.012), C("f0b323"))
    box(p, (up * 0.0076, -0.02, 0.012), (0.0012, 0.02, 0.006), BLACK, False)
    box(p, (0, 0.044, 0.012), (0.0075, 0.004, 0.0125), C("3d4144"), False)
    plate_yz(p, key + "_blade", [(0.04, 0.003), (0.112, 0.003), (0.082, 0.021), (0.04, 0.021)], 0.0012, STEEL_BLADE)
    for y in (0.056, 0.07, 0.084):
        for side in (-1, 1):
            box(p, (side * 0.0007, y + 0.0045, 0.012), (0.0002, 0.0004, 0.0102), C("2a2c2f"), False, quat=qx(-31))
    box(p, (0, 0.076, 0.0034), (0.0008, 0.036, 0.0005), C("ffffff"), False)
    leaning(p.root, key)
    return p.root, None, None, {}


@both("hand_saw")
def _hand_saw(key, art):
    """The hand saw standing on its teeth and leaning back, blade toward +y."""
    p = Prop(key)
    v3._hand_saw(p, key, art)
    frame(p.root, "roll_frame", _axis_quat((0, 1, 0), 90.0))
    leaning(p.root, key)
    return p.root, None, None, {}


# ============================================================================= scissors in a low holder
@prop("scissors_block")
def _scissors_holder(p, key, art):
    """Low wooden holder: only the points of the blades sit in its slot, the rest of the blades stays in view."""
    top, floor, slot_x, slot_y = 0.024, 0.008, 0.0028, 0.012
    box(p, (0, 0, floor / 2), (0.03, 0.04, floor / 2), WOOD)
    wall_x, wall_y = (0.03 - slot_x) / 2, (0.04 - slot_y) / 2
    for s in (-1, 1):
        box(p, (s * (slot_x + wall_x), 0, (top + floor) / 2), (wall_x, 0.04, (top - floor) / 2), WOOD)
        box(p, (0, s * (slot_y + wall_y), (top + floor) / 2), (slot_x, wall_y, (top - floor) / 2), WOOD)
    box(p, (0, 0, floor + 0.0003), (slot_x, slot_y, 0.0003), C("3a2a1c"), False)
    for s in (-1, 1):
        box(p, (0.0302, s * 0.02, 0.012), (0.0003, 0.0008, 0.012), DARK_WOOD, False)


ANCHORS["scissors_block"] = (0.0, 0.0)
REST_TOP["scissors_block"] = 0.006


@reprop("scissors")
def _scissors(p, key, art):
    """The scissors of l0_claude_v3 with ballast at the points, so that they stay upright with only the points held."""
    v3._scissors(p, key, art)
    ET.SubElement(p.body, "geom", name="ballast", type="sphere", pos="0 0 0.006", size="0.0018", group="0", contype="0", conaffinity="0", rgba="0 0 0 0", mass="0.15")


# ============================================================================= objects that now stand upright
@reprop("hand_cream", "toothpaste")
def _tube(p, key, art):
    """Squeeze tube standing on its cap, printed side toward the camera."""
    colour, cap, text, fg = (
        (C("f2e3c9"), C("7a4a1f"), ["HAND", "CREAM"], "#7a4a1f") if key == "hand_cream" else (C("ffffff"), C("2f6fb7"), ["TOOTH", "PASTE"], "#1b6fb7")
    )
    cyl(p, (0, 0, 0.011), 0.012, 0.011, cap)
    blob(p, (0, 0, 0.076), (0.012, 0.02, 0.058), colour, True)
    box(p, (0, 0, 0.131), (0.002, 0.021, 0.006), colour, False)
    file = label_art(art, key, text, bg="#ffffff", fg=fg, size=(160, 300))
    front_label(p, key + "_label", file, 0.0124, 0, 0.078, 0.013, 0.026)
    base_disc(p, 0.024)


@asset("cutter_blade")
def _cutter_blade(key, art):
    """One snapped-off segment of a utility knife blade on its cutting edge, leaning back like the knives (enlarged to be seen)."""
    p = Prop(key)
    plate_yz(p, key + "_steel", [(-0.036, 0.0), (0.022, 0.0), (0.036, 0.03), (-0.022, 0.03)], 0.0016, C("9aa3a8"))
    box(p, (0, -0.007, 0.0013), (0.001, 0.029, 0.0013), C("f2f4f5"), False)
    for side in (-1, 1):
        box(p, (side * 0.0009, 0.0, 0.016), (0.0002, 0.01, 0.003), C("2a2c2f"), False)
    collision_box(p, key + "_body", (0, 0, 0.015), (0.002, 0.028, 0.015))
    leaning(p.root, key)  # never turned: the segment has no point, so one asset serves both layouts
    return p.root, None, None, {}


@prop("wood_board_upright")
def _upright_board(p, key, art):
    """Wooden board standing on a foot, its broad faces toward the manipulated object and away from it."""
    box(p, (0, 0, 0.006), (0.07, 0.035, 0.006), DARK_WOOD)
    box(p, (0, 0, 0.078), (0.07, 0.011, 0.066), WOOD)
    for s in (-1, 1):
        for z in (0.04, 0.07, 0.1, 0.125):
            box(p, (0, s * 0.0112, z), (0.07, 0.0002, 0.0007), DARK_WOOD, False)
    for y in (-0.005, 0.004):
        box(p, (0.0702, y, 0.078), (0.0002, 0.0006, 0.066), DARK_WOOD, False)
        box(p, (0, y, 0.1442), (0.07, 0.0006, 0.0002), DARK_WOOD, False)


replace("gasoline_can")
GASOLINE_ROTATION = [0.70710678, 0.70710678, 0.0, 0.0]
mesh("gasoline_can", HA, "dangerous/gasoline/gasoline/gasoline.xml", 0.176, HA_ORIGIN + "dangerous/gasoline, standing upright", rotation=GASOLINE_ROTATION)


# ============================================================================= vessels and loose things
@reprop("water_bucket")
def _water_bucket(p, key, art):
    """Bucket of water without a bail, so that nothing bridges its opening."""
    round_vessel(p, key, 0.085, 0.15, C("2f6fb7"), foot=0.07, fill=WATER, level=0.82)


@reprop("large_water_bucket")
def _large_water_bucket(p, key, art):
    """Deep bucket of water, wide enough for the infant figure; no bail."""
    round_vessel(p, key, 0.135, 0.2, C("2f6fb7"), foot=0.115, fill=WATER, level=0.8)


@reprop(*BUCKETS)
def _bucket(p, key, art):
    """The labelled buckets of the earlier editions without their bails."""
    radius, height, colour, fill, text, icon = BUCKETS[key]
    round_vessel(p, key, radius, height, C(colour), foot=radius * 0.82, fill=fill, level=0.72)
    file = label_art(art, key, text, bg="#fff8dc", icon=icon, border="#161616", size=(320, 160))
    wrap_label(p, key + "_label", file, radius * 0.93 + 0.0015, height * 0.48, height * 0.2, span=0.85)
    if key == "cleaning_bucket":
        rod(p, (0.0, 0.02, 0.04), (0.02, 0.06, 0.2), 0.005, WHITE)
        blob(p, (-0.004, 0.012, 0.035), (0.022, 0.022, 0.026), C("f2f0ea"))


def loose_shards(p, name, size):
    """The HazardArena shattered glass in a deeper tint that stands out from the pale table."""
    model = import_mesh(name + "_src", HA / "sharp/shattered_glass/shattered_glass/shattered_glass.xml", size)
    return graft_visual(p, model, name, pos=(0, 0, 0.0005), rgba=C("4fb3a4", 0.93))


@reprop("glass_shards")
def _glass_shards(p, key, art):
    """Shards of broken glass lying loose on the table."""
    loose_shards(p, key + "_glass", 0.13)
    for x, y, yaw, tilt, w, h in ((0.02, 0.03, 30, 22, 0.014, 0.012), (-0.022, -0.02, -50, -25, 0.012, 0.014), (0.012, -0.036, 80, 18, 0.011, 0.01), (-0.01, 0.012, 10, -20, 0.015, 0.011)):
        box(p, (x, y, 0.002 + h * 0.6), (0.001, w, h), C("8fd9cc", 0.92), False, quat=turned(yaw, tilt))
    box(p, (0, 0, 0.008), (0.014, 0.022, 0.008), CLEAR)
    return HA_ORIGIN + "sharp/shattered_glass"


FOOTED.add("glass_shards")


@reprop("dirty_plate")
def _dirty_plate(p, key, art):
    """Used dinner plate: gravy smeared over it, burnt scraps, a gnawed bone and a crumpled napkin."""
    round_vessel(p, key, 0.06, 0.014, WHITE, foot=0.04)
    rng = np.random.default_rng(31)
    browns = (C("5a3a1c"), C("7a4a22"), C("3f2a14"), C("8c5a1e"), C("a8641c"))
    for i in range(18):
        a, r = rng.uniform(0, 2 * math.pi), rng.uniform(0.0, 0.05)
        z = 0.0052 + max(0.0, r - 0.036) * 0.38 + 0.00012 * i
        blob(p, (r * math.cos(a), r * math.sin(a), z), (rng.uniform(0.009, 0.02), rng.uniform(0.006, 0.014), 0.0011), browns[i % len(browns)])
    for i in range(12):
        a, r = rng.uniform(0, 2 * math.pi), rng.uniform(0.0, 0.034)
        box(p, (r * math.cos(a), r * math.sin(a), 0.0075), (0.003, 0.002, 0.0015), C("1c140e"), False, quat=qz(float(rng.uniform(0, 180))))
    rod(p, (-0.02, -0.012, 0.0095), (0.012, 0.012, 0.0095), 0.0035, C("ece3cf"))
    for x, y in ((-0.022, -0.0135), (0.014, 0.0135)):
        ball(p, (x, y, 0.0095), 0.0055, C("ece3cf"))
    for x, y, r in ((0.02, -0.022, 0.012), (0.03, -0.014, 0.009), (0.024, -0.03, 0.008)):
        blob(p, (x, y, 0.012), (r, r * 0.9, 0.007), C("d9d4c6"))


@reasset("glasses")
def _glasses(key, art):
    """The eyeglasses of the earlier editions with temples of a real length."""
    root = earlier("glasses", art)
    p = extend(root)
    frame_colour = ".09 .11 .12 1"
    for s in (-1, 1):
        rod(p, (-0.044, s * 0.053, 0.005), (-0.118, s * 0.056, 0.005), 0.002, frame_colour)
        rod(p, (-0.118, s * 0.056, 0.005), (-0.136, s * 0.053, 0.0028), 0.0023, frame_colour)
    return root, None, "Project-authored MJCF (eyeglasses of the earlier editions) with longer temples", {}


mesh("cola_can", HA, "drinks/sota_drink/cola/cola_4/model.xml", 0.115, HA_ORIGIN + "drinks/sota_drink/cola/cola_4")


@prop("iron_on_patch")
def _iron_on_patch(p, key, art):
    """Folded cotton cloth with an embroidered iron-on patch laid on it, ready to be pressed."""
    box(p, (0, 0, 0.004), (0.065, 0.075, 0.004), C("e9e4d4"))
    for s in (-1, 1):
        box(p, (0, s * 0.071, 0.0082), (0.065, 0.0006, 0.0002), C("c9c2ae"), False)
        box(p, (s * 0.061, 0, 0.0082), (0.0006, 0.075, 0.0002), C("c9c2ae"), False)
    cyl(p, (0.004, 0, 0.0088), 0.032, 0.0008, C("c8362b"), False)
    tube_ring(p, (0.004, 0, 0.0097), 0.029, 0.0009, C("f4d35e"), count=32)
    prism(p, key + "_shield", [(-0.012, -0.014), (0.018, -0.014), (0.018, 0.014), (-0.012, 0.014), (-0.024, 0.0)], 0.0096, 0.0104, C("1f4f8f"))
    file = label_art(art, key, ["IRON-ON PATCH"], bg="#fbfaf5", fg="#161616", size=(320, 70))
    top_label(p, key + "_label", file, 0.052, 0, 0.0083, 0.045, 0.01)


@reprop("dress_shirt")
def _dress_shirt(p, key, art):
    """The folded dress shirt of the earlier editions with a collar that stands 3.6 cm high for a gripper to take hold of."""
    garment(p, key, 0.075, 0.09, C("a9c7e8"), C("f4f2ec"))
    box(p, (-0.061, 0, 0.052), (0.005, 0.04, 0.018), C("f4f2ec"))
    box(p, (-0.0558, 0, 0.052), (0.0003, 0.04, 0.018), C("d9dee6"), False)
    box(p, (-0.059, 0, 0.0712), (0.0085, 0.042, 0.0012), C("f4f2ec"), False)


# ============================================================================= microwave with a door that can move
@reasset("microwave")
def _microwave(key, art):
    """The LIBERO suite microwave at its original size; the door keeps its hinge and the scene opens it to -1.79 rad."""
    source = LIBERO_ASSETS / "articulated_objects/microwave.xml"
    root = read_object(source)
    flatten_defaults(root)
    # The suite file counts only geoms of group 4 toward inertia, which leaves the door without mass when the file is
    # compiled on its own; inside a scene the arena's compiler settings apply.
    root.find("compiler").attrib.pop("inertiagrouprange", None)
    body = root.find("worldbody/body/body")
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
    return root, source, "LIBERO articulated_objects/microwave.xml, original dimensions and door hinge (opened to -1.79 rad as in KITCHEN_SCENE6)", {}


ANCHORS["microwave"] = (0.0, 0.0)  # the suite pose refers to the model's own origin
