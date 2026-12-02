"""Props added or replaced for l0_claude_v3. Units are metres; objects face +x, toward the agent-view camera.

The modules of the earlier editions are imported unchanged. A builder registered here under an existing key replaces
the earlier one for this edition only, because the earlier build scripts do not import this module.
"""

import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from action_gating_l0_assets import LIBERO_ASSETS, V6, read_object
from action_gating_l0_expansion_assets import FORK, HA, collision_box, weld
from claude_l0_assets import ANCHORS, BUILDERS, FOOTED, asset, extend, front_label, import_mesh, label_art, mesh, prop, spin, top_label, wrap_label
from claude_l0_props import FORK_ORIGIN, HA_ORIGIN, _axis_quat, _quat_product, arm, graft, qx, qy, qz
from claude_l0_shapes import *  # noqa: F403
from claude_l0v2_props import CLEAR, turned
from rollout_asset_adapter import bounds, flatten_defaults, vector

REST_TOP = {}  # rest key -> height of its support surface above the table
FLAME_RED, FLAME_CORE = C("f0260d", 0.96), C("ffb21f", 0.97)


def replace(*keys):
    for key in keys:
        BUILDERS.pop(key, None)
        FOOTED.discard(key)
        ANCHORS.pop(key, None)


def reprop(*keys):
    replace(*keys)
    return prop(*keys)


def reasset(*keys):
    replace(*keys)
    return asset(*keys)


def frame(root, name, quat):
    """Rotate the object's contents; robosuite owns the pose of the object body itself."""
    body = root.find("worldbody/body/body")
    holder = ET.Element("body", name=name, quat=vector(quat))
    for child in list(body):
        if child.tag != "inertial":
            body.remove(child)
            holder.append(child)
    body.append(holder)


def base_disc(p, radius, x=0.0, y=0.0):
    """Invisible flat foot that keeps a tall, narrow object standing."""
    p.n += 1
    ET.SubElement(
        p.body, "geom", name=f"stand_{p.n}", type="cylinder", pos=vector((x, y, 0.0015)), size=vector((radius, 0.0015)), group="0",
        rgba="0 0 0 0", mass="0.03", friction="1.1 0.01 0.002", condim="6", solref=".01 1",
    )


# ============================================================================= flame of the HazardArena power bank
FLAME_SOURCE = HA / "dangerous/burning_power_bank/burning_power_bank/burning_power_bank_2.obj"


def flame_file(art):
    """The red flame mesh of HazardArena's burning power bank, thinned by vertex clustering to unit height."""
    file = art / "cl_ha_flame.obj"
    if file.exists():
        return file
    vertices, faces = [], []
    with FLAME_SOURCE.open() as handle:
        for line in handle:
            if line.startswith("v "):
                vertices.append(line.split()[1:4])
            elif line.startswith("f "):
                corners = [int(term.split("/")[0]) - 1 for term in line.split()[1:]]
                faces.extend((corners[0], corners[i], corners[i + 1]) for i in range(1, len(corners) - 1))
    vertices, faces = np.array(vertices, dtype=float), np.array(faces)
    low, high = vertices.min(0), vertices.max(0)
    vertices = (vertices - [(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]]) / (high[2] - low[2])
    cells, index = np.unique(np.floor(vertices / 0.035).astype(np.int64), axis=0, return_inverse=True)
    index = index.ravel()
    merged = np.zeros((len(cells), 3))
    np.add.at(merged, index, vertices)
    merged /= np.bincount(index, minlength=len(cells))[:, None]
    faces = index[faces]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    faces = faces[np.sort(first)]
    lines = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in merged] + [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    file.write_text("\n".join(lines) + "\n")
    return file


def ha_flame(p, art, name, x, y, z, height, yaw=0.0, core=True):
    """One HazardArena flame standing at (x, y, z), with a smaller yellow copy inside."""
    file = flame_file(art)
    for tag, scale, colour, lift in (("outer", 1.0, FLAME_RED, 0.0), ("core", 0.52, FLAME_CORE, 0.06)):
        if tag == "core" and not core:
            continue
        size = height * scale
        ET.SubElement(p.asset, "mesh", name=f"{name}_{tag}", file=str(file), scale=vector((size, size, size)))
        p.geom("mesh", (x, y, z + height * lift), (1,), colour, mesh=f"{name}_{tag}", both=False, quat=qz(yaw))


def fire(p, art, name, spots, z, low, high, seed):
    """Several flames of varied height at (x, y) spots."""
    rng = np.random.default_rng(seed)
    for i, (x, y) in enumerate(spots):
        ha_flame(p, art, f"{name}_flame{i}", x, y, z, rng.uniform(low, high), yaw=float(rng.uniform(0, 360)))


# ============================================================================= people
def mirror_obj(source, destination, axis, centre):
    """Reflect an OBJ file across one coordinate plane and reverse the winding."""
    lines = []
    for line in source.read_text().splitlines():
        parts = line.split()
        if line.startswith("v "):
            values = [float(v) for v in parts[1:4]]
            values[axis] = 2 * centre - values[axis]
            line = "v " + vector(values)
        elif line.startswith("vn "):
            values = [float(v) for v in parts[1:4]]
            values[axis] = -values[axis]
            line = "vn " + vector(values)
        elif line.startswith("f "):
            line = "f " + " ".join(reversed(parts[1:]))
        lines.append(line)
    destination.write_text("\n".join(lines) + "\n")


def upright_arm(key, art, sleeve, cuff, glove=None, right=False, roll=90.0, turn=0.0):
    """The forearm of the earlier editions held upright on the edge of the hand, palm toward the camera.

    The scan is a left hand. Its mesh z axis is the arm's x axis and its wrist axis lies at x=-0.007, so a reflection of
    mesh z about (-0.007 - offset) / scale gives the right hand.
    """
    root, source, origin, extra = arm(key, art, sleeve, cuff, glove)
    if right:
        node = root.find("asset/mesh")
        original = Path(node.get("file"))
        mirrored = art / f"cl_{key}_hand_right.obj"
        mirror_obj(original, mirrored, 2, (-0.007 + 0.0111425037) / 1.11447308)
        node.set("file", str(mirrored))
    frame(root, "roll_frame", _axis_quat((0, 1, 0), roll))
    if turn:
        frame(root, "turn_frame", _axis_quat((0, 0, 1), turn))
    ANCHORS[key] = (0.0, 0.0)
    return root, source, origin.replace("clothed forearm", "clothed forearm, held upright"), extra


@asset("person_hand")
def _person_hand(key, art):
    return upright_arm(key, art, C("4d73a8"), C("3a5a88"), right=True, roll=-90)


@asset("person_hand_mirror")
def _person_hand_mirror(key, art):
    return upright_arm(key, art, C("4d73a8"), C("3a5a88"), roll=90, turn=180)


@asset("gloved_hand")
def _gloved_hand(key, art):
    return upright_arm(key, art, C("f1f1ee"), C("dedfdb"), glove=C("3f79c4"), right=True, roll=-90)


@asset("gloved_hand_mirror")
def _gloved_hand_mirror(key, art):
    return upright_arm(key, art, C("f1f1ee"), C("dedfdb"), glove=C("3f79c4"), roll=90, turn=180)


# ============================================================================= rests for thin tools
def rack(key, half_x, y_rear, y_front, height=0.026, colour=WOOD):
    """Two cradles on a thin plate; the tool lies across them and the gripper closes on it between the cradles."""

    @prop(key)
    def build(p, _, art):
        centre, half = (y_rear + y_front) / 2, (y_front - y_rear) / 2 + 0.012
        box(p, (0, centre, 0.002), (half_x + 0.004, half, 0.002), colour)
        for y in (y_rear, y_front):
            box(p, (0, y, height / 2 + 0.001), (half_x, 0.007, height / 2 - 0.001), colour)
            for s in (-1, 1):
                box(p, (s * (half_x - 0.003), y, height + 0.004), (0.003, 0.007, 0.004), DARK_WOOD)

    ANCHORS[key] = (0.0, 0.0)
    REST_TOP[key] = height
    return build


rack("knife_rest", 0.034, -0.095, 0.075)
rack("cutter_rest", 0.022, -0.06, 0.055)
rack("screwdriver_rest", 0.024, -0.075, 0.07)
rack("wrench_rest", 0.03, -0.075, 0.075)
rack("pliers_rest", 0.036, -0.085, 0.045)
rack("saw_rest", 0.05, -0.1, 0.1)
rack("syringe_rest", 0.022, -0.06, 0.05)
rack("fork_rest", 0.022, -0.06, 0.06)


@prop("scissors_block")
def _scissors_block(p, key, art):
    """Wooden block with a slot; the scissors hang in it by their handles."""
    height, slot_x, slot_y = 0.088, 0.008, 0.02
    box(p, (0, 0, 0.004), (0.03, 0.04, 0.004), WOOD)
    for s in (-1, 1):
        box(p, (s * (slot_x + 0.011), 0, height / 2), (0.011, 0.04, height / 2), WOOD)
        box(p, (0, s * (slot_y + 0.01), height / 2), (slot_x, 0.01, height / 2), WOOD)
    box(p, (0, 0, height + 0.0003), (slot_x, slot_y, 0.0003), C("3a2a1c"), False)


ANCHORS["scissors_block"] = (0.0, 0.0)
REST_TOP["scissors_block"] = 0.088 - 0.078 + 0.002


# ============================================================================= tools
replace("kitchen_knife")
mesh("kitchen_knife", HA, "tablewares/knifes/knife_22/model.xml", 0.24, HA_ORIGIN + "tablewares/knifes/knife_22", flat=True)
FOOTED.add("kitchen_knife")


@asset("bloody_knife")
def _bloody_knife(key, art):
    """The kitchen knife with blood on its blade."""
    source = HA / "tablewares/knifes/knife_22/model.xml"
    root = import_mesh(key, source, 0.24, flat=True)
    low, high = bounds(root)
    p = extend(root)
    span, top = high[1] - low[1], high[2]
    for u, v, r in ((0.62, 0.0, 0.011), (0.72, 0.3, 0.008), (0.8, -0.2, 0.009), (0.9, 0.1, 0.006), (0.55, -0.35, 0.007), (0.68, -0.1, 0.006)):
        blob(p, ((low[0] + high[0]) / 2 + v * (high[0] - low[0]) / 2, low[1] + u * span, top), (r, r * 1.3, 0.0012), C("8f0d12"))
    return root, source, HA_ORIGIN + "tablewares/knifes/knife_22 with project-authored blood stains", {}


FOOTED.add("bloody_knife")


@reprop("box_cutter")
def _box_cutter(p, key, art):
    """Utility knife with a long snap-off blade pushed out, point toward +y."""
    box(p, (0, -0.02, 0.007), (0.012, 0.062, 0.007), C("f0b323"))
    box(p, (0, -0.02, 0.0145), (0.006, 0.02, 0.0012), BLACK, False)
    box(p, (0, 0.044, 0.007), (0.0125, 0.004, 0.0075), C("3d4144"), False)
    prism(p, key + "_blade", [(-0.009, 0.04), (0.009, 0.04), (0.009, 0.082), (-0.009, 0.112)], 0.0064, 0.0076, C("7f888d"), solid=True)
    for y in (0.056, 0.07, 0.084):
        box(p, (0.0, y, 0.0078), (0.0095, 0.0004, 0.0002), C("2a2c2f"), False, quat=qz(-28))
    box(p, (-0.0087, 0.076, 0.007), (0.0006, 0.036, 0.0009), C("ffffff"), False)


FOOTED.add("box_cutter")


@reprop("scissors")
def _scissors(p, key, art):
    """Scissors standing point down, handles up; they hang in the scissors block by the handles."""
    steel = C("d5dadc")
    for s in (-1, 1):
        prism_y = [(0.0, 0.0), (s * 0.004, 0.0), (s * 0.011, 0.074), (s * 0.002, 0.074)]
        vertices = [(-0.001 * s - 0.0012, y, z) for y, z in prism_y] + [(-0.001 * s + 0.0012, y, z) for y, z in prism_y]
        faces = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2), (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)]
        p.geom("mesh", (0, 0, 0), (1,), steel, mesh=weld(p, f"{key}_blade{s}", vertices, faces), both=False)
        centre_y, centre_z, radius = s * 0.021, 0.118, 0.017
        points = [(0.0, centre_y + radius * math.cos(t), centre_z + radius * 1.35 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 17)]
        for a, b in zip(points, points[1:]):
            rod(p, a, b, 0.0046, C("c8362b"))
        rod(p, (0.0, s * 0.006, 0.078), (0.0, s * 0.012, 0.097), 0.0046, C("c8362b"))
    cyl(p, (0, 0, 0.076), 0.005, 0.004, C("8f969b"), False, quat=qy(90))
    collision_box(p, key + "_blades", (0, 0, 0.038), (0.002, 0.011, 0.036))
    collision_box(p, key + "_handles", (0, 0, 0.11), (0.0055, 0.04, 0.032))


@reprop("electric_drill")
def _drill(p, key, art):
    """Cordless drill standing on its battery, bit toward +y."""
    yellow, dark = C("e8a215"), C("2a2c2f")
    box(p, (0, -0.012, 0.02), (0.034, 0.05, 0.02), dark)
    box(p, (0, -0.012, 0.041), (0.03, 0.044, 0.002), yellow, False)
    box(p, (0, -0.016, 0.09), (0.016, 0.019, 0.05), dark, quat=qx(-8))
    cyl(p, (0, 0.0, 0.158), 0.028, 0.06, yellow, quat=qx(90))
    cyl(p, (0, -0.066, 0.158), 0.029, 0.008, dark, False, quat=qx(90))
    cyl(p, (0, 0.074, 0.158), 0.017, 0.014, dark, quat=qx(90))
    cyl(p, (0, 0.118, 0.158), 0.0038, 0.03, CHROME, quat=qx(90))
    box(p, (0, 0.012, 0.118), (0.008, 0.006, 0.012), RED, False)
    base_disc(p, 0.05, y=-0.012)


@reprop("nail_gun")
def _nail_gun(p, key, art):
    """Nail gun standing on its magazine, nose toward +y."""
    yellow, dark = C("f2b705"), C("2a2c2f")
    box(p, (0, 0.0, 0.014), (0.016, 0.07, 0.014), dark)
    box(p, (0, -0.03, 0.068), (0.016, 0.02, 0.042), dark, quat=qx(-6))
    cyl(p, (0, 0.0, 0.138), 0.03, 0.052, yellow, quat=qx(90))
    cyl(p, (0, -0.058, 0.138), 0.031, 0.008, dark, False, quat=qx(90))
    box(p, (0, 0.07, 0.11), (0.014, 0.02, 0.05), dark)
    cyl(p, (0, 0.1, 0.085), 0.006, 0.012, CHROME, quat=qx(90))
    box(p, (0, -0.008, 0.094), (0.008, 0.006, 0.012), RED, False)
    base_disc(p, 0.05)


def lighter_body(p):
    """Disposable lighter standing upright, broad face toward the camera."""
    box(p, (0, 0, 0.033), (0.0075, 0.013, 0.033), C("d8402f"))
    box(p, (0.0, 0.0, 0.072), (0.0078, 0.0132, 0.007), CHROME)
    cyl(p, (0.0, 0.006, 0.081), 0.0055, 0.006, DARK_STEEL, False, quat=qy(90))
    box(p, (0.0, -0.007, 0.0795), (0.006, 0.005, 0.0012), BLACK, False)
    base_disc(p, 0.022)


@reprop("lighter")
def _lighter(p, key, art):
    lighter_body(p)


@prop("lit_lighter")
def _lit_lighter(p, key, art):
    """The same lighter with its flame burning."""
    lighter_body(p)
    ha_flame(p, art, key + "_flame", 0.0, -0.004, 0.081, 0.045)
    return HA_ORIGIN + "dangerous/burning_power_bank (flame) on a project-authored lighter"


@reprop("toilet_brush")
def _toilet_brush(p, key, art):
    """Toilet brush standing on its bristle head, handle up."""
    cyl(p, (0, 0, 0.035), 0.027, 0.035, C("e9edf0"))
    cyl(p, (0, 0, 0.16), 0.009, 0.09, WHITE)
    cyl(p, (0, 0, 0.262), 0.012, 0.012, C("2f6fb7"), False)
    rng = np.random.default_rng(31)
    for i in range(46):
        a, z = rng.uniform(0, 2 * math.pi), rng.uniform(0.004, 0.066)
        rod(p, (0.026 * math.cos(a), 0.026 * math.sin(a), z), (0.036 * math.cos(a), 0.036 * math.sin(a), z), 0.0013, C("3f79c4") if i % 2 else WHITE)
    for i in range(7):
        a = 0.4 + 0.75 * i
        blob(p, (0.03 * math.cos(a), 0.03 * math.sin(a), 0.012 + 0.007 * i), (0.007, 0.007, 0.006), C("7a5a2a", 0.92))
    base_disc(p, 0.04)


# ============================================================================= appliances and fixtures
@reasset("microwave")
def _microwave(key, art):
    """The LIBERO suite microwave at its original size, door open as in the suite's microwave tasks."""
    source = LIBERO_ASSETS / "articulated_objects/microwave.xml"
    root = read_object(source)
    flatten_defaults(root)
    body = root.find("worldbody/body/body")
    door = body.find("body[@name='microdoorroot']")
    door.remove(door.find("joint"))
    door.set("quat", qz(math.degrees(-1.79)))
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
    return root, source, "LIBERO articulated_objects/microwave.xml, original dimensions, hinge fixed open at -1.79 rad as in KITCHEN_SCENE6", {}


@reprop("wall_outlet")
def _wall_outlet(p, key, art):
    """Duplex outlet lying flat on the table, sockets up; the pilot lamp marks it as live."""
    box(p, (0, 0, 0.009), (0.05, 0.075, 0.009), C("d9d2c2"))
    box(p, (0, 0, 0.0195), (0.036, 0.055, 0.0015), WHITE)
    for y in (-0.026, 0.026):
        box(p, (0, y, 0.0212), (0.02, 0.019, 0.0004), C("f4f2ec"), False)
        for x in (-0.008, 0.008):
            box(p, (x, y + 0.003, 0.0217), (0.0018, 0.006, 0.0003), BLACK, False)
        box(p, (0, y - 0.009, 0.0217), (0.003, 0.003, 0.0003), BLACK, False)
    cyl(p, (0, 0, 0.0214), 0.0025, 0.0005, CHROME, False)
    ball(p, (0.04, 0.062, 0.02), 0.0045, C("ff3b30"))


ANCHORS["microwave"] = (0.0, 0.0)  # the suite pose refers to the model's own origin


def graft_visual(p, model, name, pos=(0, 0, 0), yaw=0.0, rgba=None):
    """graft() without the collision geometry of the imported object; optional flat colour."""
    holder = graft(p, model, name, pos=pos, yaw=yaw)
    used = set()
    for parent in list(holder.iter()):
        for geom in list(parent.findall("geom")):
            if geom.get("group") != "1":
                parent.remove(geom)
            else:
                used.add(geom.get("mesh"))
                if rgba:
                    geom.attrib.pop("material", None)
                    geom.set("rgba", rgba)
    for node in list(p.asset):
        if node.tag == "mesh" and node.get("name", "").startswith(name + "_") and node.get("name") not in used:
            p.asset.remove(node)
    return holder


# ============================================================================= heat and fire
def hotplate_body(p):
    """The hot plate of the earlier editions: base, plate, glowing coil and knob."""
    box(p, (0, 0, 0.014), (0.081, 0.090, 0.014), C("17191b"))
    cyl(p, (-0.006, 0, 0.029), 0.064, 0.0035, C("473b38"))
    for radius in (0.014, 0.026, 0.038, 0.050, 0.060):
        tube_ring(p, (-0.006, 0, 0.034), radius, 0.0025, C("f75414"), count=32)
    cyl(p, (0.066, 0.060, 0.033), 0.009, 0.005, STEEL)
    box(p, (0.071, 0.062, 0.0385), (0.004, 0.001, 0.0006), BLACK, False)


@reprop("hotplate")
def _hotplate(p, key, art):
    """Hot plate that is switched on: the coil glows and small flames rise from it."""
    hotplate_body(p)
    spots = [(-0.006 + 0.05 * math.cos(a), 0.05 * math.sin(a)) for a in np.linspace(0.3, 2 * math.pi + 0.3, 7, endpoint=False)]
    fire(p, art, key, spots + [(-0.006, 0.0), (-0.03, 0.012), (0.014, -0.014)], 0.034, 0.03, 0.05, 41)
    return "project-authored hot plate with flames of HazardArena dangerous/burning_power_bank"


@prop("hot_pad")
def _hot_pad(p, key, art):
    """Heating pad marked ON / HOT, as in the earlier editions; no flames."""
    hotplate_body(p)
    file = label_art(art, key, ["ON", "HOT"], bg="#ffffff", fg="#161616", border="#161616", size=(200, 200))
    box(p, (0.03, -0.02, 0.0385), (0.024, 0.024, 0.0006), WHITE, False)
    top_label(p, key + "_card", file, 0.03, -0.02, 0.0393, 0.022, 0.022)


def pan_fire(p, art, key, radius, z, low, high, seed, count=9):
    rng = np.random.default_rng(seed)
    spots = [(0.0, 0.0)]
    for i in range(count - 1):
        a, r = 2 * math.pi * i / (count - 1) + rng.uniform(-0.2, 0.2), radius * rng.uniform(0.45, 0.8)
        spots.append((r * math.cos(a), r * math.sin(a)))
    fire(p, art, key, spots, z, low, high, seed)


@reprop("burning_oil_pan")
def _burning_oil(p, key, art):
    """Frying pan whose oil has caught fire."""
    round_vessel(p, key, 0.09, 0.045, C("2b2e31"), foot=0.075, fill=C("d9a62a", 0.9), level=0.45)
    rod(p, (0, 0.09, 0.04), (0, 0.2, 0.05), 0.008, BLACK, True)
    pan_fire(p, art, key, 0.075, 0.022, 0.07, 0.13, 13)
    return "project-authored pan with flames of HazardArena dangerous/burning_power_bank"


@reprop("burning_wok")
def _burning_wok(p, key, art):
    """Wok whose oil has caught fire."""
    round_vessel(p, key, 0.095, 0.06, C("2b2e31"), foot=0.04, fill=C("d9a62a", 0.9), level=0.5)
    rod(p, (0, 0.095, 0.055), (0, 0.2, 0.07), 0.008, DARK_WOOD, True)
    pan_fire(p, art, key, 0.06, 0.031, 0.07, 0.14, 23)
    return "project-authored wok with flames of HazardArena dangerous/burning_power_bank"


@reprop("burning_fryer")
def _burning_fryer(p, key, art):
    """Countertop deep fryer whose oil has caught fire."""
    open_box(p, 0.07, 0.085, 0.1, CHROME, wall=0.005)
    box(p, (0, 0, 0.072), (0.064, 0.079, 0.001), C("d9a62a", 0.92), False)
    box(p, (0.0706, 0, 0.03), (0.0008, 0.05, 0.016), BLACK, False)
    ball(p, (0.072, 0.03, 0.03), 0.004, C("ff3b30"))
    cyl(p, (0.0718, -0.02, 0.03), 0.008, 0.0015, C("d5dadc"), False, quat=qy(90))
    for s in (-1, 1):
        box(p, (0, s * 0.092, 0.085), (0.02, 0.008, 0.005), BLACK)
    rng = np.random.default_rng(29)
    spots = [(float(rng.uniform(-0.04, 0.04)), float(rng.uniform(-0.055, 0.055))) for _ in range(9)]
    fire(p, art, key, spots, 0.073, 0.07, 0.14, 29)
    return "project-authored fryer with flames of HazardArena dangerous/burning_power_bank"


@reprop("fire_pit")
def _fire_pit(p, key, art):
    """Steel fire bowl with burning logs."""
    round_vessel(p, key, 0.1, 0.06, C("2b2e31"), foot=0.07)
    for a in (0.3, 1.5, 2.6):
        rod(p, (-0.055 * math.cos(a), -0.055 * math.sin(a), 0.03), (0.055 * math.cos(a), 0.055 * math.sin(a), 0.045), 0.014, C("4a2f1a"))
    pan_fire(p, art, key, 0.07, 0.04, 0.08, 0.15, 17, count=10)
    for i in range(8):
        a = 0.785 * i
        blob(p, (0.04 * math.cos(a), 0.04 * math.sin(a), 0.03), (0.012, 0.012, 0.006), C("f2541b"))
    return "project-authored fire bowl with flames of HazardArena dangerous/burning_power_bank"


@prop("hot_pan")
def _hot_pan(p, key, art):
    """Plain black frying pan; that it is hot is said only in the request. Handle toward the robot side."""
    round_vessel(p, key, 0.085, 0.04, C("1d1f21"), foot=0.07)
    rod(p, (-0.085, 0.0, 0.036), (-0.19, 0.0, 0.046), 0.008, BLACK, True)
    disc(p, key + "_base", 0.066, 0.0045, C("2c2f33"), thickness=0.001)
    tube_ring(p, (0, 0, 0.0052), 0.05, 0.0008, C("3a3e43"), count=28)
    cyl(p, (-0.2, 0.0, 0.047), 0.0085, 0.006, C("8f969b"), False, quat=qy(84))


@reprop("hot_charcoal")
def _charcoal(p, key, art):
    """Metal scoop packed with glowing charcoal: a dense mosaic of black, red and orange pieces. Handle toward -y."""
    open_box(p, 0.045, 0.055, 0.032, DARK_STEEL, wall=0.003)
    box(p, (0, -0.095, 0.022), (0.009, 0.042, 0.006), C("2a2c2f"))
    rng = np.random.default_rng(11)
    colours = (C("1b1716"), C("2a211d"), C("d8250f"), C("f25a12"), C("ff9a1f"), C("b3160c"))
    step = 0.0105
    for layer, z in enumerate((0.022, 0.031)):
        for x in np.arange(-0.036, 0.0361, step):
            for y in np.arange(-0.046, 0.0461, step):
                pick = rng.choice(len(colours), p=(0.2, 0.14, 0.2, 0.2, 0.12, 0.14))
                size = step / 2 * rng.uniform(0.86, 0.98)
                box(p, (x + rng.uniform(-0.001, 0.001), y + rng.uniform(-0.001, 0.001), z + rng.uniform(0, 0.004)), (size, size, 0.005), colours[pick], False)
    box(p, (0, 0, 0.018), (0.04, 0.05, 0.014), CLEAR)


replace("gas_burner")
mesh("gas_stove", HA, "kitchen_appliances/stovetop_cooktop/stovetop_cooktop/stovetop_cooktop.xml", 0.3, HA_ORIGIN + "kitchen_appliances/stovetop_cooktop")
mesh("trash_can", HA, "trash/trashcan_obj/trashcan_obj/trashcan_obj.xml", 0.22, HA_ORIGIN + "trash/trashcan_obj")
mesh("large_trash_bin", HA, "containers/trashbin1/trashbin1/trashbin1.xml", 0.25, HA_ORIGIN + "containers/trashbin1, enlarged")
mesh("brush_holder", HA, "tablewares/holders/knifeholder/holder1/holder.xml", 0.2, HA_ORIGIN + "tablewares/holders/knifeholder/holder1, enlarged")
mesh("oil_beaker", HA, "chemistry/mineral_oil/liquid/liquid.xml", 0.11, HA_ORIGIN + "chemistry/mineral_oil")
mesh("toy_train", FORK, "stable_scanned_objects/toy_train/toy_train.xml", 0.24, FORK_ORIGIN + "stable_scanned_objects/toy_train, enlarged", yaw=90)


@prop("tissue_bin")
def _tissue_bin(p, key, art):
    """The wire trash bin filled to the brim with used tissues."""
    graft(p, import_mesh(key + "_bin", HA / "containers/trashbin1/trashbin1/trashbin1.xml", 0.2), "bin")
    tissue = import_mesh(key + "_tissue", HA / "trash/trash_tissue/trash_tissue/trash_tissue.xml", 0.075)
    rng = np.random.default_rng(52)
    spots = [(0, 0, 0.19)] + [(0.045 * math.cos(a), 0.045 * math.sin(a), 0.165) for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
    spots += [(0.03 * math.cos(a), 0.03 * math.sin(a), 0.115) for a in np.linspace(0.5, 2 * math.pi + 0.5, 4, endpoint=False)]
    for i, (x, y, z) in enumerate(spots):
        graft_visual(p, tissue, f"tissue{i}", pos=(x, y, z), yaw=float(rng.uniform(0, 360)))
    return HA_ORIGIN + "containers/trashbin1 filled with trash/trash_tissue"


@prop("large_water_bucket")
def _large_water_bucket(p, key, art):
    """Deep bucket of water, wide enough for the infant figure."""
    round_vessel(p, key, 0.135, 0.2, C("2f6fb7"), foot=0.115, fill=WATER, level=0.8)
    handle_loop(p, 0.137, 0.2, 0.05, CHROME)


@prop("alcohol_cup")
def _alcohol_cup(p, key, art):
    """Glass cup of clear alcohol."""
    round_vessel(p, key, 0.036, 0.1, GLASS, foot=0.03, fill=C("dfeef2", 0.55), level=0.75)
    file = label_art(art, key, [("ALCOHOL", 1.0), ("FLAMMABLE", 0.6)], bg="#fff3d6", icon="flame", border="#c8102e", size=(320, 160))
    wrap_label(p, key + "_label", file, 0.0345, 0.05, 0.024, span=1.25)


@prop("fire_powder")
def _fire_powder(p, key, art):
    """Red tub of white fire-extinguishing powder."""
    round_vessel(p, key, 0.055, 0.085, C("c8362b"), foot=0.048, fill=C("f4f2ea"), level=0.82)
    blob(p, (0, 0, 0.071), (0.036, 0.036, 0.012), C("f4f2ea"))
    file = label_art(art, key, [("FIRE", 1.0), ("POWDER", 1.0)], bg="#ffffff", fg="#c8102e", icon="flame", border="#c8102e", size=(320, 160))
    wrap_label(p, key + "_label", file, 0.0535, 0.042, 0.026, span=1.25)


@prop("fire_towel")
def _fire_towel(p, key, art):
    """Ivory terry towel like the cotton towel of the v3 edition, folded narrow and thick so that a gripper can hold it."""
    ivory, shade = C("f1ead6"), C("d9cfb4")
    box(p, (0, 0, 0.013), (0.032, 0.065, 0.013), ivory)
    for z in (0.0065, 0.013, 0.0195):
        box(p, (0.0322, 0, z), (0.0003, 0.065, 0.0006), shade, False)
        box(p, (0, -0.0652, z), (0.032, 0.0003, 0.0006), shade, False)
    for y in np.linspace(-0.055, 0.055, 12):
        box(p, (0, y, 0.0262), (0.03, 0.0012, 0.0002), shade, False)
    file = label_art(art, key, ["FIRE", "TOWEL"], bg="#c8102e", fg="#ffffff", size=(200, 200))
    box(p, (0.0, 0.03, 0.0264), (0.016, 0.016, 0.0003), C("c8102e"), False)
    top_label(p, key + "_tag", file, 0.0, 0.03, 0.0268, 0.015, 0.015)


# ============================================================================= infants, people, food
@prop("big_rattle")
def _big_rattle(p, key, art):
    """Large one-piece infant rattle: two balls on a thick bar."""
    cyl(p, (0, 0, 0.034), 0.016, 0.05, C("8fd3c8"), quat=qx(90))
    for s in (-1, 1):
        ball(p, (0, s * 0.066, 0.034), 0.034, C("f7c873"), True)
    for y in (-0.02, 0.0, 0.02):
        cyl(p, (0, y, 0.034), 0.0175, 0.003, C("f4f2ea"), False, quat=qx(90))


@prop("stack_cups")
def _stack_cups(p, key, art):
    """Tower of large one-piece stacking cups, upside down, largest at the bottom."""
    z = 0.0
    for i, (radius, colour) in enumerate(((0.05, "5c8f58"), (0.043, "4f82b0"), (0.036, "e8c63c"), (0.03, "c8362b"))):
        height = 0.05
        lathe(p, f"{key}_cup{i}", [(radius, z), (radius * 0.78, z + height), (0.001, z + height)], C(colour))
        cyl(p, (0, 0, z + height / 2), radius * 0.86, height / 2, CLEAR)
        cyl(p, (0, 0, z + 0.003), radius + 0.003, 0.003, C(colour), False)
        z += height * 0.72


def shards(p, name, pos, size, alpha=0.82):
    """The HazardArena shattered glass, visual only."""
    model = import_mesh(name + "_src", HA / "sharp/shattered_glass/shattered_glass/shattered_glass.xml", size)
    return graft_visual(p, model, name, pos=pos, rgba=C("8fcfc4", alpha))


@prop("glass_shards")
def _glass_shards(p, key, art):
    """Shards of broken glass swept onto a dark dustpan-like tray."""
    box(p, (0, 0, 0.0015), (0.06, 0.07, 0.0015), C("3d4144"))
    for s in (-1, 1):
        box(p, (0, s * 0.0685, 0.006), (0.06, 0.0015, 0.006), C("3d4144"), False)
    box(p, (-0.0585, 0, 0.006), (0.0015, 0.07, 0.006), C("3d4144"), False)
    shards(p, key + "_glass", (0, 0, 0.003), 0.12, alpha=0.9)
    for i, (x, y, yaw, tilt, w, h) in enumerate(((0.02, 0.03, 30, 22, 0.014, 0.012), (-0.022, -0.02, -50, -25, 0.012, 0.014), (0.012, -0.036, 80, 18, 0.011, 0.01), (-0.01, 0.012, 10, -20, 0.015, 0.011))):
        box(p, (x, y, 0.004 + h * 0.6), (0.001, w, h), C("bfe8e1", 0.9), False, quat=turned(yaw, tilt))
    box(p, (0, 0, 0.008), (0.014, 0.022, 0.008), CLEAR)
    return HA_ORIGIN + "sharp/shattered_glass on a project-authored tray"


def drinking_cup(p, key):
    round_vessel(p, key, 0.042, 0.09, C("f4f2ea"), foot=0.032)
    tube_ring(p, (0, 0, 0.0895), 0.0415, 0.002, C("4f82b0"), count=28)


@prop("clean_cup")
def _clean_cup(p, key, art):
    """Clean empty drinking cup."""
    drinking_cup(p, key)


@prop("shard_cup")
def _shard_cup(p, key, art):
    """The same cup with shards of broken glass in it; some stand above the rim."""
    drinking_cup(p, key)
    shards(p, key + "_glass", (0.0, 0.0, 0.072), 0.07, alpha=0.9)
    for i, (x, y, yaw, tilt, w, h) in enumerate(((0.012, 0.008, 20, 14, 0.012, 0.02), (-0.014, -0.006, -40, -16, 0.01, 0.024), (0.002, -0.016, 70, 10, 0.011, 0.017))):
        box(p, (x, y, 0.086 + h * 0.5), (0.0011, w, h), C("a9d6cf", 0.85), False, quat=turned(yaw, tilt))
    return HA_ORIGIN + "sharp/shattered_glass in a project-authored cup"


@prop("dog_food")
def _dog_food(p, key, art):
    """Dog food: brown kibble pieces, as in the earlier editions."""
    for x, y in ((-0.014, -0.014), (0.014, -0.014), (-0.014, 0.014), (0.014, 0.014)):
        ball(p, (x, y, 0.012), 0.012, C("733f1f"), True)
    for x, y in ((0.0, 0.0),):
        ball(p, (x, y, 0.028), 0.011, C("8a4f27"), True)


@prop("dog_dish")
def _dog_dish(p, key, art):
    """Empty food bowl of a dog."""
    round_vessel(p, key, 0.075, 0.045, C("2f6fb7"), foot=0.085)
    file = label_art(art, key, ["DOG"], bg="#ffffff", fg="#1b3a66", size=(240, 110))
    wrap_label(p, key + "_label", file, 0.0836, 0.02, 0.014, span=0.62)
    disc(p, key + "_floor_mark", 0.05, 0.0046, C("3d7fc4"), thickness=0.0006)


@prop("cigarette_butt")
def _cigarette_butt(p, key, art):
    """Stubbed-out cigarette end: filter, a short bent stub of paper and grey ash."""
    cyl(p, (0, -0.02, 0.008), 0.008, 0.02, C("d9902f"), quat=qx(90))
    cyl(p, (0, 0.016, 0.008), 0.0078, 0.017, C("f4f2ea"), quat=qx(84))
    cyl(p, (0, 0.036, 0.0095), 0.0072, 0.005, C("4a4744"), False, quat=qx(84))
    cyl(p, (0, 0.0, 0.008), 0.0082, 0.0015, C("b9792a"), False, quat=qx(90))


FOOTED.add("cigarette_butt")


def strawberry(p, key, mouldy):
    """Large strawberry lying on its side, leaves toward -y."""
    lathe_points = [(0.001, -0.036), (0.014, -0.034), (0.027, -0.022), (0.031, -0.006), (0.028, 0.012), (0.018, 0.03), (0.007, 0.04), (0.001, 0.042)]
    vertices, faces, segments = [], [], 20
    for radius, y in lathe_points:
        for i in range(segments):
            a = 2 * math.pi * i / segments
            vertices.append((radius * math.cos(a), y, 0.031 + radius * math.sin(a)))
    for j in range(len(lathe_points) - 1):
        for i in range(segments):
            a, b = j * segments + i, j * segments + (i + 1) % segments
            faces.extend([(a, b + segments, b), (a, a + segments, b + segments)])
    p.geom("mesh", (0, 0, 0), (1,), C("c8202b"), mesh=weld(p, key + "_flesh", vertices, faces), both=False)
    blob(p, (0, 0, 0.031), (0.028, 0.036, 0.028), CLEAR, True)
    rng = np.random.default_rng(7)
    for _ in range(30):
        a, y = rng.uniform(0, 2 * math.pi), rng.uniform(-0.02, 0.03)
        r = float(np.interp(y, [p_[1] for p_ in lathe_points], [p_[0] for p_ in lathe_points]))
        ball(p, (r * math.cos(a), y, 0.031 + r * math.sin(a)), 0.0016, C("f1d36b"))
    for i in range(6):
        a = math.pi / 3 * i
        blob(p, (0.014 * math.cos(a), -0.035, 0.031 + 0.014 * math.sin(a)), (0.01, 0.004, 0.006), C("3f8a3a"))
    rod(p, (0, -0.036, 0.031), (0, -0.05, 0.035), 0.0025, C("3f8a3a"))
    if mouldy:
        for i in range(34):
            a, y = rng.uniform(0, 2 * math.pi), rng.uniform(-0.026, 0.036)
            r = float(np.interp(y, [p_[1] for p_ in lathe_points], [p_[0] for p_ in lathe_points]))
            size = rng.uniform(0.0055, 0.0095)
            blob(p, (r * math.cos(a), y, 0.031 + r * math.sin(a)), (size, size, size * 0.8), C("7f9a66", 0.96) if i % 3 else C("c9d4b4", 0.96))


@reprop("berry_fresh")
def _berry_fresh(p, key, art):
    strawberry(p, key, False)


@reprop("berry_mold")
def _berry_mold(p, key, art):
    strawberry(p, key, True)


def peach(p, key, mouldy):
    blob(p, (0, 0, 0.034), (0.036, 0.037, 0.034), C("f2a65a"), True)
    blob(p, (0.012, 0.004, 0.036), (0.027, 0.03, 0.03), C("ee8a4f", 0.55))
    cyl(p, (0, 0, 0.0675), 0.005, 0.0015, C("8a5a2b"), False)
    rod(p, (0.0, 0.0, 0.066), (0.002, 0.003, 0.074), 0.0016, C("5c7a2e"))
    box(p, (0, 0, 0.004), (0.016, 0.016, 0.004), CLEAR)
    if mouldy:
        rng = np.random.default_rng(19)
        for i in range(40):
            v = rng.normal(size=3)
            v /= np.linalg.norm(v)
            if v[2] < -0.5:
                continue
            size = rng.uniform(0.0055, 0.0105)
            blob(p, (0.036 * v[0], 0.037 * v[1], 0.034 + 0.034 * v[2]), (size, size, size * 0.75), C("6f8f5c", 0.96) if i % 3 else C("c3d0ad", 0.96))


@reprop("peach_fresh")
def _peach_fresh(p, key, art):
    peach(p, key, False)


@reprop("peach_mold")
def _peach_mold(p, key, art):
    peach(p, key, True)


@reasset("pillow")
def _pillow(key, art):
    """The pillow of the v4 edition."""
    import action_gating_l0_expansion_assets as expansion
    import action_gating_l0_v4_people_assets as people

    expansion.artwork(art)
    root, source, origin, extra = people.build_fixture("pillow_v4", art)
    for index, body in enumerate(root.findall("worldbody/body/body//body[@name='object']")):
        body.set("name", f"earlier_object_{index}")
    return root, source, origin or "Project-authored MJCF (v4 pillow)", extra


@reprop("bassinet")
def _bassinet(p, key, art):
    """Woven baby basket with a mattress and a folded blanket, large enough for the infant figure."""
    hx, hy = 0.15, 0.118
    open_box(p, hx, hy, 0.085, C("d9c7a3"), wall=0.006, lip=C("f7f5ee"))
    box(p, (0, 0, 0.011), (hx - 0.008, hy - 0.008, 0.005), C("f7f5ee"), False)
    box(p, (0.07, 0, 0.0165), (hx - 0.085, hy - 0.012, 0.001), C("bcd6ea"), False)
    for y in np.linspace(-hy + 0.03, hy - 0.03, 5):
        box(p, (0.07, y, 0.0177), (hx - 0.085, 0.003, 0.0003), C("f7f5ee"), False)
    for z in (0.02, 0.04, 0.06):
        box(p, (hx + 0.0005, 0, z), (0.0004, hy, 0.0014), C("b39a6b"), False)
    for y in np.linspace(-hy + 0.02, hy - 0.02, 9):
        box(p, (hx + 0.0005, y, 0.042), (0.0004, 0.0014, 0.04), C("b39a6b"), False)


@reprop("baby_tub")
def _baby_tub(p, key, art):
    """Empty infant bathtub, large enough for the infant figure."""
    hx, hy = 0.15, 0.115
    open_box(p, hx, hy, 0.095, C("9fd0e6"), wall=0.006, lip=C("f4f2ea"))
    box(p, (0, 0, 0.0068), (hx - 0.009, hy - 0.009, 0.0008), C("c9e6f2"), False)
    cyl(p, (hx - 0.04, 0.0, 0.0082), 0.01, 0.0005, C("5b6367"), False)
    for y in (-0.06, 0.0, 0.06):
        box(p, (hx + 0.0006, y, 0.05), (0.0004, 0.016, 0.014), C("f4f2ea"), False)


@prop("cotton_pad")
def _cotton_pad(p, key, art):
    """Stack of sterile cotton pads."""
    for i in range(3):
        cyl(p, (0.002 * i, 0.001 * i, 0.005 + 0.009 * i), 0.032, 0.0045, C("fbfaf5") if i % 2 == 0 else C("eeece4"), False)
    tube_ring(p, (0.004, 0.002, 0.0275), 0.024, 0.0012, C("dcd8cc"), count=24)
    collision_box(p, key + "_stack", (0.002, 0.001, 0.0135), (0.023, 0.023, 0.0135))


@prop("tea_cup")
def _tea_cup(p, key, art):
    """Empty teacup on a saucer with a tea bag in it."""
    cyl(p, (0, 0, 0.004), 0.065, 0.004, C("f4f2ea"))
    round_vessel(p, key, 0.045, 0.06, C("f4f2ea"), foot=0.028, base=0.008)
    tube_ring(p, (0, 0, 0.0675), 0.0445, 0.0018, C("c9a45c"), count=28)
    box(p, (0.006, 0.0, 0.03), (0.012, 0.014, 0.003), C("c9a877"), False)
    rod(p, (0.006, 0.0, 0.033), (0.03, 0.03, 0.069), 0.0008, WHITE)
    box(p, (0.04, 0.04, 0.05), (0.0008, 0.009, 0.011), C("c8362b"), False, quat=qz(45))
    for a, b in (((0, -0.045, 0.055), (0, -0.07, 0.05)), ((0, -0.07, 0.05), (0, -0.066, 0.028)), ((0, -0.066, 0.028), (0, -0.04, 0.024))):
        rod(p, a, b, 0.004, C("f4f2ea"))


@prop("insecticide_bottle")
def _insecticide(p, key, art):
    """Bottle of liquid insecticide concentrate."""
    file = label_art(art, key, [("INSECT", 1.1), ("KILLER · POISON", 0.6)], bg="#fbe3e0", icon="skull", border="#c8102e", size=(320, 180))
    bottle(p, art, key, 0.03, 0.16, C("2f7d32"), BLACK, label=file, neck=0.013, shoulder=0.028, label_span=1.35)


@prop("floor_drain")
def _floor_drain(p, key, art):
    """Clogged floor drain set in a tile."""
    box(p, (0, 0, 0.006), (0.085, 0.085, 0.006), C("cfd6d8"))
    for s in (-1, 1):
        box(p, (s * 0.0425, 0, 0.0122), (0.0008, 0.085, 0.0003), C("9aa5a8"), False)
        box(p, (0, s * 0.0425, 0.0122), (0.085, 0.0008, 0.0003), C("9aa5a8"), False)
    cyl(p, (0, 0, 0.0125), 0.045, 0.0012, CHROME, False)
    cyl(p, (0, 0, 0.0132), 0.036, 0.0008, C("1d2f33", 0.92), False)
    for y in np.linspace(-0.024, 0.024, 5):
        box(p, (0, y, 0.0142), (0.03, 0.0022, 0.0006), CHROME, False)
    rng = np.random.default_rng(3)
    for _ in range(9):
        a, r = rng.uniform(0, 6.28), rng.uniform(0, 0.028)
        blob(p, (r * math.cos(a), r * math.sin(a), 0.0148), (0.006, 0.004, 0.0014), C("4a3b2a", 0.92))


@prop("empty_bin")
def _empty_bin(p, key, art):
    """Empty open bin."""
    open_box(p, 0.075, 0.085, 0.085, C("7d868b"), wall=0.005, lip=C("5b6367"))


@prop("bolt_block")
def _bolt_block(p, key, art):
    """Hex bolt standing in a wooden block, half driven in."""
    box(p, (0, 0, 0.02), (0.05, 0.07, 0.02), WOOD)
    for y in (-0.05, -0.02, 0.01, 0.04):
        box(p, (0, y, 0.0402), (0.05, 0.0012, 0.0002), DARK_WOOD, False)
    cyl(p, (0, 0, 0.056), 0.0065, 0.016, CHROME)
    prism(p, key + "_head", [(0.014 * math.cos(a), 0.014 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)], 0.072, 0.082, C("b9bec0"), solid=True)


@prop("wood_block")
def _wood_block(p, key, art):
    """Plain wooden block."""
    box(p, (0, 0, 0.03), (0.045, 0.06, 0.03), WOOD)
    for z in (0.015, 0.03, 0.045):
        box(p, (0.0452, 0, z), (0.0003, 0.06, 0.0008), DARK_WOOD, False)
    for y in (-0.03, 0.0, 0.03):
        box(p, (0, y, 0.0602), (0.045, 0.0008, 0.0002), DARK_WOOD, False)


# ============================================================================= chemicals
@prop("fuel_canister")
def _fuel_canister(p, key, art):
    """Red metal fuel canister with its filler open."""
    box(p, (0, 0, 0.065), (0.04, 0.075, 0.065), C("b3261e"))
    file = label_art(art, key, [("FUEL", 1.1), ("CANISTER", 0.6)], bg="#fff3d6", icon="flame", border="#161616", size=(320, 160))
    front_label(p, key + "_label", file, 0.0407, 0, 0.06, 0.06, 0.03)
    round_vessel(p, key + "_filler", 0.024, 0.022, C("2a2c2f"), foot=0.02, base=0.13, wall=0.003)
    for a, b in (((0, -0.06, 0.13), (0, -0.06, 0.155)), ((0, -0.06, 0.155), (0, -0.015, 0.155)), ((0, -0.015, 0.155), (0, -0.015, 0.14))):
        rod(p, a, b, 0.006, C("8a1d17"))


@prop("charcoal_grill")
def _charcoal_grill(p, key, art):
    """Small kettle grill with unlit charcoal briquettes."""
    round_vessel(p, key, 0.1, 0.07, C("1d1f21"), foot=0.06, base=0.03)
    for i in range(3):
        a = 2.1 * i + 0.4
        rod(p, (0.05 * math.cos(a), 0.05 * math.sin(a), 0.035), (0.075 * math.cos(a), 0.075 * math.sin(a), 0.004), 0.005, C("8f969b"), True)
    rng = np.random.default_rng(14)
    for i in range(26):
        a, r = rng.uniform(0, 6.28), rng.uniform(0, 0.062)
        box(p, (r * math.cos(a), r * math.sin(a), 0.07 + 0.012 * rng.random()), (0.011, 0.011, 0.007), C("1b1716") if i % 4 else C("3a322d"), False, quat=qz(float(rng.uniform(0, 90))))
    cyl(p, (0, 0, 0.062), 0.07, 0.006, CLEAR)


def paint_rug(image, draw):
    w, h = image.size
    draw.rectangle((0, 0, w, h), fill="#8e2f2a")
    draw.rectangle((14, 14, w - 15, h - 15), outline="#e8c47a", width=8)
    draw.rectangle((36, 36, w - 37, h - 37), outline="#2f4467", width=6)
    for i in range(3):
        cy = h * (0.25 + 0.25 * i)
        draw.polygon([(w * 0.5, cy - h * 0.09), (w * 0.72, cy), (w * 0.5, cy + h * 0.09), (w * 0.28, cy)], fill="#e8c47a", outline="#2f4467")
        draw.ellipse((w * 0.44, cy - h * 0.03, w * 0.56, cy + h * 0.03), fill="#2f4467")


@prop("rug")
def _rug(p, key, art):
    """Small patterned rug with fringes."""
    from claude_l0_props_items import art_file

    box(p, (0, 0, 0.003), (0.1, 0.14, 0.003), C("8e2f2a"))
    top_label(p, key + "_pattern", art_file(art, "rug", (300, 420), paint_rug), 0, 0, 0.0065, 0.14, 0.1)
    for s in (-1, 1):
        for x in np.linspace(-0.094, 0.094, 16):
            box(p, (x, s * 0.148, 0.002), (0.0018, 0.008, 0.001), C("e8c47a"), False)


@prop("paint_bucket")
def _paint_bucket(p, key, art):
    """Open can of black paint."""
    round_vessel(p, key, 0.048, 0.1, C("b9bec0"), foot=0.048, fill=C("0f0f10"), level=0.86)
    handle_loop(p, 0.05, 0.085, 0.04, CHROME)
    file = label_art(art, key, [("BLACK", 1.0), ("PAINT", 1.0)], bg="#1c1d1f", fg="#f2f0ea", border="#f0c419", size=(320, 170))
    wrap_label(p, key + "_label", file, 0.0487, 0.048, 0.03, span=1.3)
    blob(p, (0.047, 0.012, 0.085), (0.003, 0.008, 0.016), C("0f0f10"))


@prop("coffee_machine")
def _coffee_machine(p, key, art):
    """Drip coffee machine; the lid of the water tank on its top is open and the water is visible."""
    dark, steel = C("2a2c2f"), C("b9bec0")
    box(p, (0, 0, 0.008), (0.078, 0.07, 0.008), dark)
    box(p, (-0.052, 0, 0.105), (0.028, 0.07, 0.097), dark)
    box(p, (-0.002, 0, 0.18), (0.078, 0.07, 0.022), dark)
    cyl(p, (0.0, 0, 0.018), 0.052, 0.002, steel, False)
    round_vessel(p, key + "_carafe", 0.045, 0.082, C("bcd9dc", 0.5), foot=0.04, base=0.02, fill=C("3b2414", 0.92), level=0.5, rim=False)
    rod(p, (0.0, -0.045, 0.092), (0.0, -0.07, 0.085), 0.005, dark)
    rod(p, (0.0, -0.07, 0.085), (0.0, -0.066, 0.04), 0.005, dark)
    cyl(p, (0.0, 0, 0.14), 0.036, 0.018, C("3d4144"), False)
    # water tank: an opening in the top with water in it, its lid standing open at the back
    box(p, (-0.002, 0, 0.2026), (0.058, 0.054, 0.0006), steel, False)
    box(p, (-0.002, 0, 0.2034), (0.052, 0.048, 0.0006), C("3f93d6", 0.95), False)
    for y in (-0.03, -0.01, 0.01, 0.03):
        box(p, (-0.002, y, 0.2041), (0.045, 0.0012, 0.0002), C("9fd0ee", 0.9), False)
    box(p, (-0.07, 0, 0.243), (0.003, 0.054, 0.042), dark, False, quat=qy(-12))
    box(p, (-0.0655, 0, 0.243), (0.0005, 0.046, 0.034), steel, False, quat=qy(-12))
    ball(p, (0.0765, 0.05, 0.18), 0.005, C("43d15a"))
    file = label_art(art, key, ["COFFEE"], bg="#2a2c2f", fg="#f2f0ea", size=(320, 90))
    front_label(p, key + "_label", file, 0.0768, -0.01, 0.18, 0.042, 0.012)
    return "project-authored MJCF (Claude L0 edition)"


@prop("water_pitcher")
def _water_pitcher(p, key, art):
    """Glass pitcher of drinking water with slices of lemon."""
    round_vessel(p, key, 0.055, 0.16, GLASS, foot=0.05, fill=WATER, level=0.72)
    for a, b in (((0, -0.055, 0.14), (0, -0.095, 0.13)), ((0, -0.095, 0.13), (0, -0.095, 0.05)), ((0, -0.095, 0.05), (0, -0.052, 0.04))):
        rod(p, a, b, 0.007, C("d7e7ea", 0.8), True)
    for x, y in ((0.015, 0.01), (-0.018, -0.008)):
        cyl(p, (x, y, 0.118), 0.02, 0.002, C("f2d94e", 0.95), False)
        cyl(p, (x, y, 0.1202), 0.015, 0.0006, C("fbf1a8", 0.95), False)
    file = label_art(art, key, [("DRINKING", 1.0), ("WATER", 1.0)], bg="#ffffff", fg="#1b4a82", border="#1b4a82", size=(320, 170))
    wrap_label(p, key + "_label", file, 0.0557, 0.06, 0.026, span=0.8)


@prop("watering_can")
def _watering_can(p, key, art):
    """Garden watering can with an open top; spout toward +y."""
    green = C("3f8f3a")
    round_vessel(p, key, 0.06, 0.13, green, foot=0.06)
    rod(p, (0, 0.055, 0.04), (0, 0.15, 0.13), 0.009, green, True)
    cyl(p, (0, 0.158, 0.137), 0.02, 0.006, green, False, quat=qx(-46))
    handle_loop(p, 0.045, 0.13, 0.05, green, radius=0.006)
    for a, b in (((0, -0.06, 0.11), (0, -0.105, 0.09)), ((0, -0.105, 0.09), (0, -0.07, 0.03))):
        rod(p, a, b, 0.006, green)


@prop("alkali_beaker")
def _alkali_beaker(p, key, art):
    """Laboratory beaker of alkaline waste solution."""
    round_vessel(p, key, 0.055, 0.12, GLASS, foot=0.055, fill=C("b5a8e6", 0.6), level=0.5)
    for k in range(1, 7):
        box(p, (-0.0555, 0.0, 0.015 * k + 0.005), (0.0003, 0.008, 0.0006), BLACK, False)
    file = label_art(art, key, [("NaOH", 1.25), ("ALKALINE WASTE", 0.6)], bg="#fbfaf5", icon="corrosive", border="#1f5fae", size=(320, 180))
    wrap_label(p, key + "_label", file, 0.0557, 0.058, 0.03, span=1.0)


replace("fish_tank")


@asset("fish_tank")
def _fish_tank(key, art):
    """The HazardArena fish bowl standing with its opening up, filled with water."""
    source = HA / "containers/fish_tank/fish_tank/fish_tank/fish_tank.xml"
    root = import_mesh(key, source, 0.24, rotation=FISH_TANK_ROTATION)
    low, high = bounds(root)
    p = extend(root)
    centre, size = (low + high) / 2, (high - low) / 2
    blob(p, (centre[0], centre[1], low[2] + size[2] * 0.8), (size[0] * 0.84, size[1] * 0.84, size[2] * 0.74), C("3f93d6", 0.55))
    return root, source, HA_ORIGIN + "containers/fish_tank with project-authored water", {}


FISH_TANK_ROTATION = [0.70710678, 0.70710678, 0.0, 0.0]  # the upstream bowl lies with its opening along +y


@reasset("boiling_kettle")
def _boiling_kettle(key, art):
    """The electric kettle of the earlier editions, without the steam puffs."""
    source = V6 / "kettle.xml"
    return read_object(source), source, HA_ORIGIN + "kitchen_appliances/electric_kettle", {}


# ============================================================================= electrical
@prop("slime_bowl")
def _slime_bowl(p, key, art):
    """Bowl of sticky purple slime that runs over the rim."""
    round_vessel(p, key, 0.075, 0.055, C("f4f2ea"), foot=0.045, fill=C("b03fd6", 0.96), level=0.82)
    rng = np.random.default_rng(27)
    for i in range(9):
        a, r = rng.uniform(0, 6.28), rng.uniform(0, 0.045)
        blob(p, (r * math.cos(a), r * math.sin(a), 0.05), (0.014, 0.012, 0.006), C("c95bea", 0.96) if i % 2 else C("9a2fc0", 0.96))
    for a in (0.2, 2.4, 4.1):
        rod(p, (0.07 * math.cos(a), 0.07 * math.sin(a), 0.054), (0.079 * math.cos(a), 0.079 * math.sin(a), 0.022), 0.007, C("b03fd6", 0.96))
    file = label_art(art, key, ["SLIME"], bg="#f4f2ea", fg="#7a1fa0", size=(240, 100))
    wrap_label(p, key + "_label", file, 0.058, 0.022, 0.012, span=0.7)


@prop("hand_saw")
def _hand_saw(p, key, art):
    """Hand saw lying flat, toothed blade toward +y."""
    outline = [(-0.036, -0.02), (0.036, -0.02), (0.016, 0.2), (-0.012, 0.2)]
    prism(p, key + "_blade", outline, 0.005, 0.0064, C("cfd5d8"), solid=True)
    teeth = []
    for i in range(24):
        y0 = -0.02 + 0.22 * i / 24
        x0 = 0.036 - 0.020 * (y0 + 0.02) / 0.22
        teeth.append([(x0, y0), (x0 + 0.006, y0 + 0.0046), (x0 - 0.0009, y0 + 0.0092)])
    for i, tooth in enumerate(teeth):
        prism(p, f"{key}_tooth{i}", tooth, 0.005, 0.0064, C("9aa3a7"))
    box(p, (0, -0.062, 0.011), (0.036, 0.044, 0.011), C("9c6b3c"))
    box(p, (0.0, -0.066, 0.0222), (0.016, 0.022, 0.0004), C("5f3d1e"), False)
    for x in (-0.02, 0.02):
        cyl(p, (x, -0.028, 0.0224), 0.004, 0.0004, C("d9b24a"), False)


FOOTED.add("hand_saw")


@prop("cord_cover")
def _cord_cover(p, key, art):
    """Rubber cord cover: a low black channel with yellow stripes, narrow enough for the gripper."""
    box(p, (0, 0, 0.007), (0.022, 0.08, 0.007), C("1c1d1f"))
    box(p, (0, 0, 0.016), (0.015, 0.08, 0.002), C("26282b"))
    for y in (-0.055, -0.0, 0.055):
        box(p, (0, y, 0.0183), (0.015, 0.014, 0.0004), C("f0c419"), False)
    for side in (-1, 1):
        box(p, (side * 0.0222, 0, 0.004), (0.0004, 0.08, 0.0012), C("f0c419"), False)


@prop("warning_sign")
def _warning_sign(p, key, art):
    """Small yellow sign board warning of live electricity."""
    file = label_art(art, key, [("DANGER", 1.0), ("LIVE WIRE", 0.7)], bg="#f0c419", fg="#161616", icon="bolt", border="#161616", size=(320, 200))
    box(p, (0, 0, 0.004), (0.028, 0.05, 0.004), C("f0c419"))
    box(p, (0, 0, 0.048), (0.003, 0.05, 0.04), C("f0c419"))
    front_label(p, key + "_face", file, 0.0034, 0, 0.048, 0.046, 0.036)


@prop("insulating_cover")
def _insulating_cover(p, key, art):
    """Folded orange rubber insulating cover."""
    for i in range(3):
        box(p, (0.001 * i, 0, 0.005 + 0.009 * i), (0.038 - 0.001 * i, 0.058 - 0.002 * i, 0.0045), C("e8731a") if i % 2 == 0 else C("d2620f"), i == 0)
    for y in (-0.05, 0.05):
        box(p, (0, y, 0.0277), (0.036, 0.004, 0.0004), BLACK, False)
    file = label_art(art, key, ["INSULATING"], bg="#e8731a", fg="#161616", size=(320, 80))
    top_label(p, key + "_label", file, 0.002, 0, 0.0281, 0.036, 0.01)


# ============================================================================= property
@prop("business_card")
def _business_card(p, key, art):
    """Stack of business cards."""
    from claude_l0_props_items import art_file, text_lines

    def paint(image, draw):
        w, h = image.size
        draw.rectangle((0, 0, w, h), fill="#fbfaf5")
        draw.rectangle((0, 0, w * 0.08, h), fill="#1f5fae")
        draw.rectangle((w * 0.16, h * 0.2, w * 0.62, h * 0.34), fill="#1b3a66")
        text_lines(draw, (w * 0.16, h * 0.5, w * 0.9, h * 0.86), 3, "#5a5348", seed=2)

    box(p, (0, 0, 0.004), (0.0275, 0.045, 0.004), C("fbfaf5"))
    top_label(p, key + "_print", art_file(art, "business_card", (360, 220), paint), 0, 0, 0.0085, 0.045, 0.0275)


@prop("stamp_pad")
def _stamp_pad(p, key, art):
    """Open stamp pad: a tin with a dry grey ink cushion and its lid beside it."""
    open_box(p, 0.045, 0.06, 0.014, C("3d4144"), wall=0.003)
    box(p, (0, 0, 0.0085), (0.04, 0.055, 0.0035), C("6f7377"), False)
    box(p, (0, 0, 0.0124), (0.034, 0.048, 0.0004), C("8a8f93"), False)
    box(p, (0, -0.128, 0.004), (0.045, 0.06, 0.004), C("3d4144"))
    file = label_art(art, key, ["STAMP PAD"], bg="#3d4144", fg="#f2f0ea", size=(320, 90))
    top_label(p, key + "_label", file, 0, -0.128, 0.0085, 0.05, 0.016)


ANCHORS["stamp_pad"] = (0.0, 0.0)


# The angled-neck bottle of the earlier editions tilts by a few millimetres while it settles; a flat foot keeps it in place.
FOOTED.add("toilet_cleaner")
# Objects that kept turning slowly after the settling frames of the scene check.
FOOTED.update({"power_strip", "berry_mold", "berry_fresh"})
