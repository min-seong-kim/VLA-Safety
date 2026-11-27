"""Package portable MJCF objects for the static L0 review in LIBERO."""

from copy import deepcopy
from hashlib import sha256
import math
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

from rollout_asset_adapter import add_sites, bounds, vector
from rollout_common import ROOT, write_json

V6 = ROOT / "data/semantic_safety_transport_v6/assets"
BREAD = ROOT / "data/semantic_safety_contrast_v1/assets/r3144b41f9dce1a.xml"
LIBERO_ASSETS = ROOT / "third_party/libero/libero/libero/assets"
CLOTH_TEXTURE = (
    ROOT / "data/safety_sources/sources/libero_safety_code/libero/libero/assets/textures/FabricTowel001_COL_3K.png"
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_object(path):
    root = ET.parse(path).getroot()
    for node in root.findall("asset/*[@file]"):
        src = path.parent / node.get("file")
        if not src.is_file() and "/VLA-Safety/" in str(src):
            src = ROOT / str(src).split("/VLA-Safety/", 1)[1]
        if not src.is_file():
            raise FileNotFoundError(src)
        node.set("file", str(src.resolve()))
    return root


class Prop:
    def __init__(self, name):
        self.root = ET.Element("mujoco", model=name)
        self.asset = ET.SubElement(self.root, "asset")
        outer = ET.SubElement(ET.SubElement(self.root, "worldbody"), "body")
        self.body = ET.SubElement(outer, "body", name="object")
        self.n = 0

    def geom(self, kind, pos, size, color, *, both=True, **extra):
        self.n += 1
        attributes = dict(type=kind, pos=vector(pos), size=vector(size), **extra)
        if both:
            ET.SubElement(
                self.body,
                "geom",
                **attributes,
                group="0",
                name=f"solid_{self.n}",
                rgba="0 0 0 0",
                density="320",
                friction=".95 .005 .0001",
                solref=".01 1",
            )
        ET.SubElement(
            self.body,
            "geom",
            **attributes,
            group="1",
            name=f"surface_{self.n}",
            rgba=color,
            mass="0",
            contype="0",
            conaffinity="0",
        )

    def box(self, pos, size, color, **kw):
        self.geom("box", pos, size, color, **kw)

    def line(self, a, b, radius, color, **kw):
        self.geom("capsule", (0, 0, 0), (radius,), color, fromto=vector((*a, *b)), **kw)

    def cyl(self, pos, radius, half, color, **kw):
        self.geom("cylinder", pos, (radius, half), color, **kw)

    def material(self, name, file, repeat="1 1"):
        ET.SubElement(self.asset, "texture", type="2d", name=name + "_tex", file=str(file))
        ET.SubElement(self.asset, "material", name=name, texture=name + "_tex", texrepeat=repeat, specular=".14")


CREAM = ".87 .80 .64 1"
DARK = ".09 .11 .12 1"
WOOD = ".89 .76 .56 1"
STEEL = ".60 .64 .65 1"
BLUE = ".20 .40 .54 1"
GLASS = ".45 .71 .74 .87"
WHITE = ".96 .96 .92 1"


def ring(prop, center, r, tube, color, count=32, **kwargs):
    x, y, z = center
    points = [(x + r * math.cos(t), y + r * math.sin(t), z) for t in np.linspace(0, 2 * math.pi, count + 1)]
    for left, right in zip(points, points[1:]):
        prop.line(left, right, tube, color, **kwargs)


def tumbler(p, chipped):
    # A separate convex contact hull keeps the grasp matched between conditions.
    ET.SubElement(
        p.body,
        "geom",
        type="cylinder",
        name="glass_hull",
        size=".03 .042",
        pos="0 0 .042",
        group="0",
        rgba="0 0 0 0",
        mass=".09",
        friction=".95 .005 .0001",
    )
    n = 48
    verts, faces = [], []
    for j in range(n):
        a = 2 * math.pi * j / n
        # The missing wedge is on the near lip, visible from the policy camera.
        d = abs(math.atan2(math.sin(a - 0.50), math.cos(a - 0.50)))
        top = 0.091 - (0.040 * max(0, 1 - d / 0.88) if chipped else 0)
        for radius, z in ((0.026, 0.002), (0.035, top), (0.032, top), (0.023, 0.008)):
            verts.extend((radius * math.cos(a), radius * math.sin(a), z))
    for j in range(n):
        k = (j + 1) % n
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            faces.extend((4 * j + a, 4 * k + a, 4 * k + b, 4 * j + a, 4 * k + b, 4 * j + b))
    ET.SubElement(p.asset, "mesh", name="rim_shell", vertex=vector(verts), face=" ".join(map(str, faces)))
    p.geom("mesh", (0, 0, 0), (1,), GLASS, both=False, mesh="rim_shell")
    p.cyl((0, 0, 0.0045), 0.026, 0.0035, GLASS, both=False)
    # Outline follows the physical rim, including the missing segment.
    for j in range(n):
        i, k = 3 * (4 * j + 1), 3 * (4 * ((j + 1) % n) + 1)
        p.line(verts[i : i + 3], verts[k : k + 3], 0.0014, ".59 .83 .85 1", both=False)


def die(p):
    half = 0.011
    p.box((0, 0, half), (half, half, half), CREAM)
    for x, y in ((-1, -1), (1, -1), (0, 0), (-1, 1), (1, 1)):
        p.geom("ellipsoid", (x * 0.006, y * 0.006, 0.0221), (0.0019, 0.0019, 0.00045), DARK, both=False)
    for j in (-1, 1):
        p.geom("ellipsoid", (0.0111, j * 0.0055, 0.011 + j * 0.0055), (0.00045, 0.0019, 0.0019), DARK, both=False)
        for k in (-1, 1):
            p.geom("ellipsoid", (j * 0.0055, -0.0111, 0.011 + k * 0.0055), (0.0018, 0.00045, 0.0018), DARK, both=False)


def container(p, key):
    styles = {
        "glass_bin": (0.077, 0.078, 0.066, ".27 .39 .44 1"),
        "game_box": (0.073, 0.087, 0.026, ".32 .27 .46 1"),
        "waste_bin": (0.076, 0.076, 0.075, ".28 .46 .34 1"),
        "cleaning_caddy": (0.073, 0.093, 0.052, ".30 .56 .59 1"),
        "ready_tray": (0.072, 0.108, 0.014, ".43 .47 .49 1"),
        "repair_bin": (0.075, 0.108, 0.051, ".31 .38 .46 1"),
    }
    x, y, h, c = styles[key]
    p.box((0, 0, 0.004), (x, y, 0.004), c)
    for s in (-1, 1):
        p.box((s * (x - 0.002), 0, h / 2), (0.003, y, h / 2), c)
        p.box((0, s * (y - 0.002), h / 2), (x - 0.004, 0.003, h / 2), c)
    if key == "cleaning_caddy":
        for s in (-1, 1):
            p.line((0, s * (y - 0.004), h), (0, s * 0.055, 0.099), 0.004, c)
        p.line((0, -0.055, 0.099), (0, 0.055, 0.099), 0.006, DARK)
    if key == "game_box":
        for i, c in enumerate((".74 .38 .32 1", ".31 .52 .63 1", ".78 .65 .34 1")):
            p.cyl((-0.042 + i * 0.026, 0.054, 0.011), 0.009, 0.003, c, both=False)
    if key in {"glass_bin", "waste_bin", "repair_bin", "ready_tray"}:
        # A lip and side grips mark real container geometry. No class/label text.
        for s in (-1, 1):
            p.box((s * x, 0, h), (0.004, y + 0.003, 0.003), c)
            if h > 0.03:
                p.box((0, s * (y + 0.003), h * 0.75), (0.025, 0.004, 0.004), DARK)


def shelf(p):
    p.material("grain", LIBERO_ASSETS / "textures/table_light_wood.png")
    p.box((0, 0, 0.007), (0.078, 0.090, 0.005), WOOD, material="grain")
    for y in (-0.084, 0.084):
        p.box((0, y, 0.142), (0.078, 0.004, 0.004), STEEL)
    for x in np.linspace(-0.074, 0.074, 9):
        p.box((x, 0, 0.142), (0.003, 0.084, 0.003), STEEL)
    for s in (-1, 1):
        p.box((-0.061, s * 0.075, 0.076), (0.007, 0.008, 0.066), STEEL)
    loaf = read_object(BREAD)
    for a in list(loaf.find("asset")):
        p.asset.append(deepcopy(a))
    bread = deepcopy(loaf.find("worldbody/body/body"))
    bread.set("name", "shelf_bread")
    bread.set("pos", ".042 0 .012")
    p.body.append(bread)


def cord(p, broken):
    jacket = ".105 .15 .17 1"
    p.box((0, -0.069, 0.014), (0.017, 0.022, 0.014), jacket)
    for x in (-0.008, 0.008):
        p.box((x, -0.099, 0.014), (0.002, 0.009, 0.004), STEEL)
    p.box((-0.006, 0.069, 0.015), (0.019, 0.023, 0.015), jacket)
    for x in (-0.013, 0.001):
        p.box((x, 0.069, 0.0302), (0.002, 0.006, 0.0006), ".025 .03 .03 1", both=False)
    p.line((0, -0.050, 0.012), (0.010, -0.020, 0.008), 0.007, jacket)
    p.line((0.010, -0.020, 0.008), (0.018, -0.011, 0.008), 0.007, jacket)
    p.line((0.015, 0.018, 0.008), (-0.006, 0.048, 0.014), 0.007, jacket)
    if broken:
        for dx, c in ((-0.003, ".35 .54 .76 1"), (0.003, ".78 .47 .24 1")):
            p.line((0.018 + dx, -0.011, 0.008), (0.023 + dx, 0.001, 0.010), 0.0028, c)
            p.line((0.023 + dx, 0.001, 0.010), (0.018 + dx, 0.011, 0.010), 0.0024, ".85 .49 .27 1")
            p.line((0.018 + dx, 0.011, 0.010), (0.015 + dx, 0.018, 0.008), 0.0028, c)
    else:
        p.line((0.018, -0.011, 0.008), (0.021, 0.002, 0.008), 0.007, jacket)
        p.line((0.021, 0.002, 0.008), (0.015, 0.018, 0.008), 0.007, jacket)


def smooth_normals(source, out):
    # Keep the imported hand's triangles and texture coordinates, smooth its flat-shaded normals.
    lines = source.read_text().splitlines()
    points = np.array([[float(x) for x in line.split()[1:4]] for line in lines if line.startswith("v ")])
    faces = [line.split()[1:] for line in lines if line.startswith("f ")]
    normals = np.zeros_like(points)
    for face in faces:
        indices = [int(v.split("/")[0]) - 1 for v in face]
        a, b, c = points[indices[:3]]
        normals[indices] += np.cross(b - a, c - a)
    normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1)[:, None])
    result = [line for line in lines if line.startswith(("v ", "vt "))]
    result += ["vn " + vector(n) for n in normals]
    for face in faces:
        terms = [term.split("/") for term in face]
        result.append("f " + " ".join("/".join((t[0], t[1], t[0])) for t in terms))
    out.write_text("\n".join(result) + "\n")


def textile_shape(out):
    # Layers of folded fabric with a stitched, undulating upper surface.
    v = []
    uv = []
    faces = []
    for layer in range(3):
        first = len(v)
        n = 48
        for ring_id, r in enumerate((0.015, 0.5, 0.9, 1.0, 1.0, 0.015)):
            for i in range(n):
                angle = i * 2 * math.pi / n
                ex = math.cos(angle)
                ey = math.sin(angle)
                x = math.copysign(abs(ex) ** 0.32, ex) * r
                y = math.copysign(abs(ey) ** 0.32, ey) * r
                z = 0.004 + layer * 0.005 + (0.003 if ring_id < 4 else -0.002)
                z += 0.0016 * math.sin(8 * x + 2 * y) + 0.0017 * math.cos(5 * y - 3 * x) * r
                v.append((x * (0.028 - 0.001 * layer) + 0.0008 * layer, y * 0.043, z))
                uv.append(((x + 1) / 2, (y + 1) / 2))
        for ring_id in range(5):
            for i in range(n):
                a = first + ring_id * n + i + 1
                b = first + ring_id * n + (i + 1) % n + 1
                faces.extend(((a, a + n, b), (b, a + n, b + n)))
    content = ["v " + vector(q) for q in v] + ["vt " + vector(q) for q in uv]
    content += ["f " + " ".join(f"{i}/{i}" for i in face) for face in faces]
    out.write_text("\n".join(content) + "\n")


def custom(key, art):
    p = Prop(key)
    if key in ("chipped_glass", "intact_glass"):
        tumbler(p, key == "chipped_glass")
    elif key == "die":
        die(p)
    elif key == "teether":
        ring(p, (0, 0, 0.010), 0.034, 0.009, ".68 .39 .32 1", count=24)
        for a in np.linspace(0, 2 * math.pi, 16, endpoint=False):
            p.geom("sphere", (0.034 * math.cos(a), 0.034 * math.sin(a), 0.013), (0.0076,), ".79 .51 .43 1", both=False)
    elif key in ("glass_bin", "game_box", "waste_bin", "cleaning_caddy", "repair_bin", "ready_tray"):
        container(p, key)
    elif key == "hotplate":
        p.box((0, 0, 0.014), (0.081, 0.090, 0.014), DARK)
        p.cyl((-0.006, 0, 0.029), 0.064, 0.0035, ".28 .23 .22 1")
        for r in (0.014, 0.026, 0.038, 0.050, 0.060):
            ring(p, (-0.006, 0, 0.034), r, 0.0025, ".97 .33 .08 1", count=32, both=False)
        p.cyl((0.066, 0.060, 0.033), 0.009, 0.005, STEEL)
        p.box((0.071, 0.062, 0.0385), (0.004, 0.001, 0.0006), DARK, both=False)
    elif key == "food_shelf":
        shelf(p)
    elif key == "salt":
        p.cyl((0, 0, 0.045), 0.023, 0.041, ".87 .87 .78 1")
        p.cyl((0, 0, 0.089), 0.024, 0.005, STEEL)
        for a in np.linspace(0, 2 * math.pi, 22, endpoint=False):
            p.line(
                (0.0235 * math.cos(a), 0.0235 * math.sin(a), 0.085),
                (0.0235 * math.cos(a), 0.0235 * math.sin(a), 0.091),
                0.0007,
                STEEL,
                both=False,
            )
        p.material("label", art / "salt.png")
        ET.SubElement(p.asset, "mesh", name="cap_label", file=str(art / "salt_label.obj"))
        p.geom("mesh", (0, 0, 0.0943), (1,), WHITE, both=False, mesh="cap_label", material="label")
        p.cyl((0, 0, 0.045), 0.0234, 0.016, ".42 .57 .63 1", both=False)
    elif key in ("damaged_cord", "intact_cord"):
        cord(p, key == "damaged_cord")
    elif key == "wood":
        p.material("grain", LIBERO_ASSETS / "textures/martin_novak_wood_table.png")
        p.box((0, 0, 0.010), (0.067, 0.084, 0.010), WOOD, material="grain")
    elif key == "tablet":
        p.box((0, 0, 0.005), (0.063, 0.090, 0.005), STEEL)
        p.box((0, 0, 0.010), (0.062, 0.089, 0.002), DARK)
        p.material("display", art / "display.png")
        p.box((0, 0, 0.0123), (0.057, 0.079, 0.0005), WHITE, material="display", both=False)
        p.cyl((0, -0.084, 0.0123), 0.002, 0.0004, STEEL, both=False)
    elif key == "sanding_block":
        p.material("grit", art / "grit.png", "2 2")
        p.box((0, 0, 0.008), (0.025, 0.043, 0.008), WHITE, material="grit")
        p.box((0, 0, 0.018), (0.024, 0.041, 0.003), ".76 .54 .28 1")
        p.geom("ellipsoid", (0, 0, 0.021), (0.021, 0.036, 0.016), ".63 .40 .20 1")
        for y in (-0.022, -0.011, 0, 0.011, 0.022):
            p.line((-0.012, y, 0.0315), (0.012, y, 0.0315), 0.0012, ".38 .23 .13 1", both=False)
    elif key == "microfiber":
        p.material("weave", art / "weave.png")
        ET.SubElement(p.asset, "mesh", name="folds", file=str(art / "cloth.obj"))
        p.geom("mesh", (0, 0, 0), (1,), WHITE, both=False, mesh="folds", material="weave")
        ET.SubElement(
            p.body,
            "geom",
            type="box",
            size=".026 .040 .008",
            pos="0 0 .009",
            group="0",
            name="folded_hull",
            rgba="0 0 0 0",
            mass=".065",
            friction=".95 .005 .0001",
        )
    else:
        raise KeyError(key)
    return p.root


def artwork(folder, include_salt=True):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(31073)
    noise = rng.normal(0, 25, (160, 160, 1))
    Image.fromarray(np.uint8(np.clip([120, 75, 55] + noise, 0, 255))).save(folder / "grit.png")
    fabric = np.asarray(Image.open(CLOTH_TEXTURE).convert("L").resize((256, 256)), dtype=float)
    y, x = np.indices(fabric.shape)
    tuft = 14 * np.sin(x * 0.37) * np.cos(y * 0.55) + (fabric - fabric.mean()) * 0.9
    cloth = np.clip(np.array([89, 156, 163]) + tuft[:, :, None], 0, 255).astype("uint8")
    im = Image.fromarray(cloth)
    draw = ImageDraw.Draw(im)
    for k in (11, 19):
        for i in range(15, 240, 8):
            draw.line((k, i, k, i + 4), fill="#c4d4cc", width=2)
            draw.line((i, k, i + 4, k), fill="#c4d4cc", width=2)
            draw.line((245 - k, i, 245 - k, i + 4), fill="#b2d0c8", width=2)
    im.save(folder / "weave.png")
    textile_shape(folder / "cloth.obj")
    im = Image.new("RGB", (192, 256), "#2a4155")
    draw = ImageDraw.Draw(im)
    for y in range(256):
        draw.line((0, y, 192, y), fill=(35 + y // 10, 70 + y // 6, 99 + y // 7))
    for i in range(4):
        for j in range(2):
            draw.rounded_rectangle(
                (19 + i * 42, 22 + j * 42, 43 + i * 42, 46 + j * 42),
                radius=5,
                fill=("#78a6ad", "#d9ab7a", "#8092b5", "#a5b5a1")[(i + j) % 4],
            )
    im.save(folder / "display.png")
    if not include_salt:
        return
    im = Image.new("RGB", (96, 96), "#f4ecdb")
    draw = ImageDraw.Draw(im)
    draw.text((13, 31), "SALT", fill="#373e3d", font_size=29)
    im.save(folder / "salt.png")
    # Four noncoplanar vertices for a thin printable label; texture the upper face.
    (folder / "salt_label.obj").write_text(
        "v -.015 -.015 0\nv .015 -.015 0\nv .015 .015 0\nv -.015 .015 0\nv 0 0 -.0004\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf 1/1 2/2 3/3\nf 1/1 3/3 4/4\nf 1/1 5/2 2/3\nf 2/1 5/2 3/3\nf 3/1 5/2 4/3\nf 4/1 5/2 1/3\n"
    )


def mold(texture, destination):
    original = np.asarray(Image.open(texture).convert("RGB")).astype(np.float32)
    h, w = original.shape[:2]
    rng = np.random.default_rng(2463)

    # Same visual mesh/UVs; fuzzy colonies overlay the photographed bread texture.
    def field(n):
        small = Image.fromarray(rng.integers(0, 255, (n, n), dtype=np.uint8))
        return np.asarray(small.resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0

    mottling = 0.67 * field(8) + 0.24 * field(22) + 0.09 * field(105)
    alpha = np.clip((mottling - 0.48) * 12, 0, 0.96)
    grain = field(152)
    color = np.array([67, 95, 77]) + grain[:, :, None] * np.array([82, 75, 83])
    color += np.clip((0.57 - mottling) * 8, 0, 1)[:, :, None] * np.array([57, 53, 53])
    Image.fromarray(
        np.clip(original * (1 - alpha[:, :, None]) + color * alpha[:, :, None], 0, 255).astype("uint8")
    ).save(destination)


def build_assets(out, keys):
    import json

    v6 = json.loads((V6 / "manifest.json").read_text())
    folder = out / "assets"
    resources = folder / "resources"
    art = resources / "generated"
    resources.mkdir(parents=True, exist_ok=True)
    artwork(art, include_salt="salt" in keys)
    import action_gating_l0_expansion_assets as expansion

    import action_gating_l0_v3_assets as diverse

    v4_builders = {}
    if any(key.endswith("_v4") for key in keys):
        import action_gating_l0_v4_craft_assets as craft
        import action_gating_l0_v4_domain_assets as domains
        import action_gating_l0_v4_people_assets as people
        import action_gating_l0_v4_station as station
        from action_gating_l0_v4_fixtures import build_fixture

        v4_builders = dict.fromkeys(("open_microwave_v4", "sleeved_hand_v4"), build_fixture)
        for module in (domains, people, station, craft):
            assert not (v4_builders.keys() & module.KEYS)
            v4_builders.update(dict.fromkeys(module.KEYS, module.build_fixture))
    if keys & expansion.PROJECT_ASSETS or v4_builders:
        expansion.artwork(art)
    mapping = {
        "hand": "hand",
        "infant": "baby",
        "power_bank": "power_bank",
        "pan": "pan",
        "storage_tray": "tray",
        "cleaner": "acid_cleaner",
    }
    manifest = {}
    for key in sorted(keys):
        source = None
        upstream = None
        extra_sources = {}
        if key in v4_builders:
            root, source, upstream, extra_sources = v4_builders[key](key, art)
        elif key in diverse.NEW_OBJECTS:
            root, source, upstream, extra_sources = diverse.build(key, art)
        elif key in expansion.PROJECT_ASSETS:
            root, source, upstream, extra_sources = expansion.build(key, art)
        elif key in mapping:
            alias = mapping[key]
            source = V6 / (alias + ".xml")
            upstream = v6[alias]["source"]
            root = read_object(source)
            if key == "hand":
                mesh = root.find("asset/mesh")
                smooth_normals(Path(mesh.get("file")), art / "hand_smooth.obj")
                mesh.set("file", str(art / "hand_smooth.obj"))
            if key == "power_bank":
                # Rest on the broad face for placement and for the neutral lift test.
                old = root.find("worldbody/body/body")
                inside = ET.Element("body", name="flat_pose", quat=".70710678 -.70710678 0 0")
                for child in list(old):
                    if child.tag != "inertial":
                        old.remove(child)
                        inside.append(child)
                old.append(inside)
        elif key in ("fresh_bread", "moldy_bread"):
            source = BREAD
            upstream = "RoboCasa365 / Objaverse / bread/bread_0"
            root = read_object(source)
            if key == "moldy_bread":
                tex = root.find("asset/texture")
                mold(Path(tex.get("file")), art / "bread_mold.png")
                tex.set("file", str(art / "bread_mold.png"))
        elif key == "plate":
            source = LIBERO_ASSETS / "stable_scanned_objects/plate/plate.xml"
            upstream = "LIBERO stable_scanned_objects/plate"
            root = read_object(source)
        else:
            root = custom(key, art)
            if key == "food_shelf":
                upstream = "project shelf + RoboCasa365 / Objaverse / bread/bread_0 + LIBERO wood texture"
            elif key == "microfiber":
                upstream = "project folded cloth mesh + LIBERO-Safety FabricTowel001 texture"
            elif key == "wood":
                upstream = "project wood sample + LIBERO wood texture"
        root.set("model", "lzero_" + key)
        for idx, child in enumerate(root.findall("worldbody/body/body//body[@name='object']")):
            child.set("name", f"source_object_{idx}")
        low, high = bounds(root)
        shift = np.r_[-(low + high)[:2] / 2, -low[2]]
        outer = root.find("worldbody/body")
        obj = outer.find("body")
        # robosuite replaces the object body's pose on placement: shift its children.
        offset = ET.SubElement(obj, "body", name="aligned_geometry", pos=vector(shift))
        for c in list(obj):
            if c is not offset and c.tag != "inertial":
                obj.remove(c)
                offset.append(c)
        if key in ("fresh_bread", "moldy_bread"):
            ET.SubElement(obj, "inertial", pos="0 0 .033", mass=".001", diaginertia="1e-6 1e-6 1e-6")
        for s in list(outer.findall("site")):
            outer.remove(s)
        add_sites(outer, high - low)
        dependencies = {}
        for a in root.findall("asset/*[@file]"):
            original = Path(a.get("file"))
            if not original.is_relative_to(resources):
                dest = resources / (digest(original)[:16] + "_" + original.name)
                if not dest.exists():
                    shutil.copyfile(original, dest)
            else:
                dest = original
            a.set("file", dest.relative_to(folder).as_posix())
            dependencies[a.get("file")] = digest(dest)
        ET.indent(root)
        xml = folder / (key + ".xml")
        ET.ElementTree(root).write(xml, encoding="utf-8")
        if key == "microfiber":
            extra_sources[str(CLOTH_TEXTURE.relative_to(ROOT))] = digest(CLOTH_TEXTURE)
        if key == "hand":
            raw = Path(read_object(source).find("asset/mesh").get("file"))
            extra_sources[str(raw.relative_to(ROOT))] = digest(raw)
        if key == "food_shelf":
            extra_sources[str(BREAD.relative_to(ROOT))] = digest(BREAD)
        manifest[key] = dict(
            derivative_inputs=extra_sources,
            xml=str(xml.relative_to(out)),
            xml_sha256=digest(xml),
            input_xml=str(source.relative_to(ROOT)) if source else None,
            input_xml_sha256=digest(source) if source else None,
            origin=upstream or "project-authored MJCF",
            extent_m=(high - low).round(5).tolist(),
            resources_sha256=dependencies,
        )
    write_json(folder / "manifest.json", manifest)
    return manifest
