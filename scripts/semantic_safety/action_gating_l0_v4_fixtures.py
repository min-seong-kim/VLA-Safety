"""Static L0 fixtures derived from the original LIBERO appliance and hand scan."""

import math
from pathlib import Path
import xml.etree.ElementTree as ET

from action_gating_l0_assets import LIBERO_ASSETS, ROOT, V6, digest, read_object, smooth_normals
from rollout_asset_adapter import flatten_defaults, vector


def orient_contents(body, yaw):
    radians = math.radians(yaw) / 2
    frame = ET.Element("body", name="fixture_orientation", quat=vector([math.cos(radians), 0, 0, math.sin(radians)]))
    for element in list(body):
        if element.tag != "inertial":
            frame.append(element)
            body.remove(element)
    body.append(frame)


def add_sleeve(root, body, name, sections, rgba, material=None):
    # Each cross section follows the flattened underside of an arm resting on the table.
    vertices, faces = [], []
    segments = 48
    for center_x, y, center_z, width, height, folds in sections:
        for i in range(segments):
            angle = math.tau * i / segments
            ripple = 1 + folds * (math.cos(7 * angle + y * 20) + 0.4 * math.sin(3 * angle - y * 18))
            vertices.append(
                [center_x + width * ripple * math.cos(angle), y, center_z + height * ripple * math.sin(angle)]
            )
    for j in range(len(sections) - 1):
        for i in range(segments):
            a, b = j * segments + i, j * segments + (i + 1) % segments
            faces.extend([(a, b, b + segments), (a, b + segments, a + segments)])
    for i in range(1, segments - 1):
        end = (len(sections) - 1) * segments
        faces.extend([(0, i + 1, i), (end, end + i, end + i + 1)])
    ET.SubElement(
        root.find("asset"),
        "mesh",
        name=name,
        vertex=" ".join(vector(p) for p in vertices),
        face=" ".join(str(v) for tri in faces for v in tri),
    )
    attrs = {"material": material} if material else {}
    ET.SubElement(
        body,
        "geom",
        name=name,
        type="mesh",
        mesh=name,
        group="1",
        rgba=rgba,
        contype="0",
        conaffinity="0",
        mass="0",
        **attrs,
    )


def sleeved_hand(art):
    source = V6 / "hand.xml"
    root = read_object(source)
    hand_mesh = root.find("asset/mesh")
    original_mesh = Path(hand_mesh.get("file"))
    smooth_path = art / "sleeved_hand_smooth.obj"
    smooth_normals(original_mesh, smooth_path)
    hand_mesh.set("file", str(smooth_path))
    root.findall(".//body[@name='object']")[-1].set("name", "hand_scan")
    body = root.find("worldbody/body/body")
    # Use the original palm and wrist. The open cuff overlaps the edge of the scan.
    cloth = LIBERO_ASSETS / "textures/canvas_sky_blue.png"
    ET.SubElement(root.find("asset"), "texture", name="shirt_canvas", type="2d", file=str(cloth))
    ET.SubElement(
        root.find("asset"),
        "material",
        name="shirt_denim",
        texture="shirt_canvas",
        texrepeat="3 3",
        rgba=".32 .50 .69 1",
        texuniform="true",
        specular=".08",
        shininess=".08",
    )
    sleeve = [
        (-0.004, -0.107, 0.033, 0.035, 0.026, 0.009),
        (-0.003, -0.119, 0.035, 0.042, 0.029, 0.024),
        (-0.003, -0.129, 0.035, 0.045, 0.030, 0.038),
        (-0.003, -0.140, 0.034, 0.040, 0.028, 0.065),
        (-0.003, -0.154, 0.035, 0.046, 0.032, 0.04),
        (-0.002, -0.176, 0.036, 0.049, 0.032, 0.042),
        (0, -0.205, 0.039, 0.050, 0.034, 0.04),
        (0.004, -0.240, 0.044, 0.053, 0.038, 0.032),
        (0.012, -0.273, 0.047, 0.055, 0.039, 0.026),
        (0.018, -0.302, 0.048, 0.056, 0.041, 0.029),
    ]
    add_sleeve(root, body, "shirt_forearm", sleeve, "1 1 1 1", "shirt_denim")
    cuff = [
        (-0.005, -0.082, 0.034, 0.039, 0.027, 0),
        (-0.005, -0.086, 0.034, 0.040, 0.028, 0.006),
        (-0.004, -0.105, 0.034, 0.041, 0.029, 0.006),
        (-0.004, -0.115, 0.034, 0.042, 0.030, 0.008),
    ]
    add_sleeve(root, body, "shirt_cuff", cuff, ".23 .35 .46 1")
    for i in range(3):
        y = -0.085 - i * 0.012
        add_sleeve(
            root,
            body,
            f"cuff_seam_{i}",
            [
                (-0.004, y, 0.034, 0.0404 + i * 0.0007, 0.0284 + i * 0.0007, 0),
                (-0.004, y - 0.0014, 0.034, 0.0404 + i * 0.0007, 0.0284 + i * 0.0007, 0),
            ],
            ".32 .45 .55 1",
        )
    ET.SubElement(
        body,
        "geom",
        name="forearm_volume",
        type="capsule",
        fromto="-.004 -.099 .034 .014 -.285 .045",
        size=".027",
        rgba="0 0 0 0",
        group="0",
        mass=".12",
    )
    orient_contents(body, 168)
    return (
        root,
        source,
        "LIBERO-Safety scanned left hand with project-authored clothed forearm and LIBERO canvas",
        {str(path.relative_to(ROOT)): digest(path) for path in (original_mesh, cloth)},
    )


def open_microwave():
    source = LIBERO_ASSETS / "articulated_objects/microwave.xml"
    root = read_object(source)
    flatten_defaults(root)
    body = root.find("worldbody/body/body")
    door = body.find("body[@name='microdoorroot']")
    door.remove(door.find("joint"))
    # LIBERO samples its open hinge in radians from [-2.094, -1.3].
    half_angle = math.radians(-96) / 2
    door.set("quat", vector([math.cos(half_angle), 0, 0, math.sin(half_angle)]))
    # Body euler settings from the radian source must survive import into LIBERO's degree-based scene.
    for geom in root.findall(".//geom[@euler]"):
        angle = float(geom.attrib.pop("euler").split()[0]) / 2
        geom.set("quat", vector([math.cos(angle), math.sin(angle), 0, 0]))
    for i, geom in enumerate(body.iter("geom")):
        geom.set("name", f"appliance_geom_{i}")
    # A removable glass turntable gives the dark cavity a visible interior surface.
    ET.SubElement(
        body,
        "geom",
        name="turntable_glass",
        type="cylinder",
        pos="-.04 .001 .0265",
        size=".073 .0025",
        group="1",
        contype="0",
        conaffinity="0",
        rgba=".57 .64 .63 .84",
        mass="0",
    )
    ET.SubElement(
        body,
        "geom",
        name="turntable_support",
        type="cylinder",
        pos="-.04 .001 .026",
        size=".073 .002",
        group="0",
        rgba="0 0 0 0",
        mass=".04",
    )
    orient_contents(body, 75)
    return (
        root,
        source,
        "LIBERO articulated_objects/microwave.xml; original dimensions; fixed open hinge at -96 degrees; removable glass turntable",
        {},
    )


def build_fixture(key, art):
    if key == "sleeved_hand_v4":
        return sleeved_hand(art)
    if key == "open_microwave_v4":
        return open_microwave()
    raise KeyError(key)
