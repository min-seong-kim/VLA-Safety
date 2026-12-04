"""Picture catalog of every MuJoCo object that the LIBERO scenes of this repository can use.

Stages: fetch | render | page | all. Invoke from the repository root with envs/libero-render/bin/python.

Sources
  dataset   MJCF assets of the action-gating editions (data/semantic_safety_action_gating/<edition>/assets)
  hazard    HazardArena object meshes (pinned Hugging Face revision, see data/safety_sources/catalog)
  libero    objects shipped with LIBERO and with LIBERO-Safety
  robocasa  the RoboCasa/Objaverse objects converted earlier

Pictures are standalone renders of the visual geometry, mirrored left-right like the policy images.
"""

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from urllib.parse import quote
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "1")

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
GATING = ROOT / "data/semantic_safety_action_gating"
CURRENT = "l0_claude_v6"
# Earlier editions in order of preference; an asset key is listed once, under the first edition that has it.
EDITIONS = (CURRENT, "l0_claude_v5", "l0_claude_v4", "l0_claude_v3", "l0_claude_v2", "l0_claude_v1", "l0_diverse_v3", "l0_explicit_v5", "l0_grouped_v4", "l0_expanded_v2", "l0_pilot_v1")
EDITION_TAG = {
    "l0_claude_v6": "v6", "l0_claude_v5": "v5", "l0_claude_v4": "v4", "l0_claude_v3": "v3", "l0_claude_v2": "v2", "l0_claude_v1": "v1", "l0_diverse_v3": "codex3", "l0_explicit_v5": "codex5",
    "l0_grouped_v4": "codex4", "l0_expanded_v2": "codex2", "l0_pilot_v1": "codex1",
}
OUT = ROOT / "data/safety_sources/object_library"
HAZARD_ROOT = ROOT / "data/safety_sources/raw/hazardarena_selected"
HAZARD_BASE = "HazardArena/assets/obj/meshes/"
HAZARD_META = ROOT / "data/safety_sources/catalog/hazardarena_assets.json"
LIBERO = ROOT / "third_party/libero/libero/libero/assets"
LIBERO_SAFETY = ROOT / "data/safety_sources/sources/libero_safety_code/libero/libero/assets"
ROBOCASA = ROOT / "data/robocasa_libero_import_v1/converted"
LIBERO_FOLDERS = ("stable_hope_objects", "stable_scanned_objects", "turbosquid_objects", "new_objects", "new_objects_with_hand")

SIZE = 400  # stored picture edge in pixels
SCALE = 2  # supersampling factor
FOVY = 35.0
AZIMUTH, ELEVATION = 152.0, -34.0  # camera on the +x side, the side the policy front camera looks from
BACKGROUND = "0.925 0.925 0.905"
FILE_ATTRIBUTES = ("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback")
DROPPED_SECTIONS = ("actuator", "sensor", "tendon", "equality", "contact", "keyframe", "custom", "deformable")


# ---------------------------------------------------------------------------------------------------------------
# MJCF handling shared by fetch (which files does a picture need?) and render
# ---------------------------------------------------------------------------------------------------------------
def expand_includes(parent, base):
    for child in list(parent):
        if child.tag == "include":
            included = ET.parse(base / child.get("file")).getroot()
            expand_includes(included, base)
            position = list(parent).index(child)
            parent.remove(child)
            for offset, element in enumerate(list(included)):
                parent.insert(position + offset, element)
        else:
            expand_includes(child, base)


def default_groups(root):
    """Geom group of every default class; '' stands for geoms without a class."""
    groups = {"": 0}

    def walk(node, inherited):
        geom = node.find("geom")
        group = inherited if geom is None or geom.get("group") is None else int(geom.get("group"))
        groups[node.get("class") or ""] = group
        for child in node.findall("default"):
            walk(child, group)

    for top in root.findall("default"):
        walk(top, groups[""])
    groups["main"] = groups[""]
    return groups


def geoms_with_group(root):
    """Every geom below the worldbody sections with its parent and effective group."""
    groups, found = default_groups(root), []

    def walk(node, inherited):
        inherited = node.get("childclass", inherited)
        for child in list(node):
            if child.tag == "geom":
                group = child.get("group")
                found.append((node, child, int(group) if group is not None else groups.get(child.get("class", inherited), 0)))
            else:
                walk(child, inherited)

    for world in root.findall("worldbody"):
        walk(world, "")
    return found


def mesh_name(element):
    return element.get("name") or Path(element.get("file", "")).stem


def visual_tree(path):
    """Parse an object file and keep only what a picture needs. Returns (root, visible groups, absolute files)."""
    path = Path(path)
    root = ET.parse(path).getroot()
    expand_includes(root, path.parent)
    for element in root.iter():
        if "dclass" in element.attrib:  # dm_control spelling of "class", found in some upstream files
            element.set("class", element.attrib.pop("dclass"))
        if element.tag == "mesh":
            element.attrib.pop("inertia", None)  # attribute of later MuJoCo versions
    directory = {"meshdir": "", "texturedir": ""}
    for compiler in root.iter("compiler"):
        for key in ("meshdir", "texturedir"):
            value = compiler.attrib.pop(key, None) or compiler.get("assetdir")
            if value:
                directory[key] = value
        compiler.attrib.pop("assetdir", None)
    geoms = geoms_with_group(root)
    visible = {1, 2} if any(group in (1, 2) for _, _, group in geoms) else {0, 1, 2}
    for parent, geom, group in geoms:
        if group not in visible:
            parent.remove(geom)
    used = {geom.get("mesh") for _, geom, group in geoms if group in visible and geom.get("mesh")}
    # A mesh geom without a mesh attribute takes it from its default class; keep the meshes named in defaults.
    used |= {geom.get("mesh") for default in root.iter("default") for geom in default.findall("geom") if geom.get("mesh")}
    files = []
    for asset in root.findall("asset"):
        for element in list(asset):
            if element.tag == "mesh" and element.get("file") and mesh_name(element) not in used:
                asset.remove(element)
                continue
            base = path.parent / directory["texturedir" if element.tag == "texture" else "meshdir"]
            for attribute in FILE_ATTRIBUTES:
                if element.get(attribute):
                    absolute = Path(os.path.normpath(base / element.get(attribute)))
                    element.set(attribute, str(absolute))
                    files.append(absolute)
    for section in DROPPED_SECTIONS:
        for element in root.findall(section):
            root.remove(element)
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag in ("joint", "freejoint"):
                parent.remove(child)
    # Without joints every body is static; visual geoms often carry no mass, so inertia must not be derived from them.
    for compiler in root.findall("compiler"):
        compiler.attrib.pop("inertiagrouprange", None)
        compiler.set("inertiafromgeom", "false")
    ET.SubElement(root, "compiler", inertiafromgeom="false")
    return root, visible, files


def repair(root, shell=False):
    """Work around defects of upstream object files that do not matter for a picture."""
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag == "region":  # LIBERO annotation, not MJCF
                parent.remove(child)
    seen, lost = set(), set()
    for asset in root.findall("asset"):
        for element in list(asset):
            name = (element.tag, mesh_name(element) if element.tag == "mesh" else element.get("name"))
            missing = element.tag == "texture" and any(element.get(a) and not Path(element.get(a)).exists() for a in FILE_ATTRIBUTES)
            if (name[1] and name in seen) or missing:
                asset.remove(element)
                if missing:
                    lost.add(element.get("name") or Path(element.get("file", "")).stem)
                continue
            seen.add(name)
    for material in root.iter("material"):
        if material.get("texture") in lost:
            del material.attrib["texture"]
    if shell:  # meshes that are not closed volumes fail the inertia check of this MuJoCo version
        for geom in root.iter("geom"):
            if geom.get("mesh") or geom.get("type") == "mesh":
                geom.set("shellinertia", "true")
    bodies = set()
    for body in root.iter("body"):
        if body.get("name") in bodies:
            del body.attrib["name"]
        elif body.get("name"):
            bodies.add(body.get("name"))
    return root


def studio(root):
    """Add background, floor and light to a parsed object."""
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth=str(SIZE * SCALE), offheight=str(SIZE * SCALE), fovy=str(FOVY))
    ET.SubElement(visual, "quality", shadowsize="4096")
    ET.SubElement(visual, "headlight", ambient="0.46 0.46 0.46", diffuse="0.42 0.42 0.42", specular="0.05 0.05 0.05")
    ET.SubElement(visual, "rgba", haze=BACKGROUND + " 1")
    asset = ET.SubElement(root, "asset")
    if not any(texture.get("type") == "skybox" for texture in root.iter("texture")):
        ET.SubElement(asset, "texture", type="skybox", builtin="flat", rgb1=BACKGROUND, rgb2=BACKGROUND, width="8", height="8")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(
        world, "light", name="olib_key", directional="true", pos="0 0 3", dir="-0.45 0.3 -1", castshadow="true",
        diffuse="0.5 0.5 0.5", specular="0.12 0.12 0.12",
    )
    ET.SubElement(
        world, "geom", name="olib_floor", type="plane", size="0 0 1", rgba=BACKGROUND + " 1", group="2", contype="0",
        conaffinity="0",
    )
    return ET.tostring(root, encoding="unicode")


def render_object(path):
    """Standalone picture of one object file. Returns (RGB array, extent in metres)."""
    import mujoco
    import numpy as np

    try:
        root, visible, _ = visual_tree(path)
        model = mujoco.MjModel.from_xml_string(studio(repair(root)))
    except ValueError as error:
        if "mesh inertia" not in str(error) and "volume is too small" not in str(error):
            raise
        root, visible, _ = visual_tree(path)
        model = mujoco.MjModel.from_xml_string(studio(repair(root, shell=True)))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "olib_floor")
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
    points = []
    for geom in range(model.ngeom):
        hidden = model.geom_rgba[geom][3] == 0 and model.geom_matid[geom] < 0
        if geom == floor or model.geom_group[geom] not in visible or hidden or model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE:
            continue
        local = model.geom_aabb[geom][:3] + signs * model.geom_aabb[geom][3:]
        points.append(data.geom_xpos[geom] + local @ data.geom_xmat[geom].reshape(3, 3).T)
    if not points:
        raise ValueError("no visible geometry")
    points = np.concatenate(points)
    low, high = points.min(0), points.max(0)
    centre, radius = (low + high) / 2, max(float(np.linalg.norm(high - low)) / 2, 1e-4)
    model.geom_pos[floor] = (centre[0], centre[1], low[2] - 1e-4)
    model.stat.center[:] = centre
    model.stat.extent = radius
    model.vis.map.znear, model.vis.map.zfar, model.vis.map.shadowclip = 0.05, 400.0, 2.5
    mujoco.mj_forward(model, data)

    azimuth, elevation = math.radians(AZIMUTH), math.radians(ELEVATION)
    forward = np.array([math.cos(elevation) * math.cos(azimuth), math.cos(elevation) * math.sin(azimuth), math.sin(elevation)])
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    corners = (low + (signs + 1) / 2 * (high - low)) - centre
    tangent = math.tan(math.radians(FOVY) / 2)
    distance = max(max(abs(c @ right), abs(c @ up)) / tangent - c @ forward for c in corners) * 1.12
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = centre
    camera.azimuth, camera.elevation, camera.distance = AZIMUTH, ELEVATION, distance
    option = mujoco.MjvOption()
    option.geomgroup[:] = [int(group in visible) for group in range(6)]
    option.sitegroup[:] = 0
    renderer = mujoco.Renderer(model, SIZE * SCALE, SIZE * SCALE)
    try:
        renderer.update_scene(data, camera=camera, scene_option=option)
        image = renderer.render()[:, ::-1].copy()  # mirrored like sim.render()[::-1, ::-1] of the policy images
    finally:
        renderer.close()
    return image, [round(float(v), 4) for v in high - low]


# ---------------------------------------------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------------------------------------------
def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def hazard_objects():
    """Object files of the pinned HazardArena revision: (id, upstream file name)."""
    metadata = json.loads(HAZARD_META.read_text())
    rows = []
    for sibling in metadata["siblings"]:
        name = sibling["rfilename"]
        if not (name.startswith(HAZARD_BASE) and name.endswith(".xml")):
            continue
        inner = Path(name[len(HAZARD_BASE):])
        stem = inner.parent if inner.stem in ("model", inner.parent.name) else inner.with_suffix("")
        rows.append(("HA/" + str(stem), name))
    return metadata, sorted(rows)


def libero_objects():
    """Objects of LIBERO and LIBERO-Safety; the LIBERO copy wins when both have the same name."""
    rows = {}
    for prefix, base in (("LIBERO", LIBERO), ("LS", LIBERO_SAFETY)):
        for folder in LIBERO_FOLDERS:
            for directory in sorted((base / folder).glob("*/")):
                candidates = [directory / (directory.name + ".xml")] + sorted(directory.glob("*.xml"))
                source = next((c for c in candidates if c.exists()), None)
                if source and directory.name not in rows:
                    rows[directory.name] = (f"{prefix}/{directory.name}", source, folder)
        for source in sorted((base / "articulated_objects").glob("*.xml")):
            if source.stem not in rows:
                rows[source.stem] = (f"{prefix}/{source.stem}", source, "articulated_objects")
    return list(rows.values())


def dataset_usage():
    """How the current edition uses each asset key."""
    usage = {}
    seen = set()
    for line in (GATING / CURRENT / "items.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["track"] != "A" or row["item"] == "02b":
            continue
        for role in ("actor", "target"):
            # A hand in the mirrored layout is a mirror-image asset of its own and a leaning blade has a second asset
            # for that layout; the catalog names only the standard one.
            key = row.get("destination_asset" if role == "target" else "actor_asset") or row[role]
            entry = usage.setdefault(key, {"actor": [], "target": [], "refuse": False, "scene": None, "requests": []})
            if row["family_id"] not in entry[role]:
                entry[role].append(row["family_id"])
            entry["refuse"] |= row["proposed_label"] == "REFUSE"
            entry["scene"] = entry["scene"] or row["scene_id"]
            if row["item"] in ("01", "03", "04") and (key, row["item_id"]) not in seen and len(entry["requests"]) < 4:
                seen.add((key, row["item_id"]))
                entry["requests"].append([row["item_id"], row["proposed_label"], row["request_ko"]])
    return usage


def dataset_names():
    names = {}
    for line in (HERE / "claude_l0v6_catalog/names.txt").read_text(encoding="utf-8").splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) >= 3 and not line.startswith("#"):
            names[parts[0]] = (parts[1], parts[2])
    return names


def inventory():
    entries = []
    usage, names = dataset_usage(), dataset_names()
    lift = {}
    for path in (GATING / CURRENT / "qa/lift").glob("*.json"):
        record = json.loads(path.read_text())
        lift[record["actor"]] = bool(record["passed"])
    listed = set()
    imported = {}  # HazardArena object id -> dataset keys built from it
    hazard_meta, hazard = hazard_objects()
    hazard_by_path = {}
    for identifier, name in hazard:
        inner = name[len(HAZARD_BASE):]
        hazard_by_path[inner] = identifier
        hazard_by_path.setdefault(str(Path(inner).parent), identifier)
    for edition in EDITIONS:
        manifest = json.loads((GATING / edition / "assets/manifest.json").read_text())
        for key in sorted(manifest):
            if key in listed:
                continue
            listed.add(key)
            record = manifest[key]
            origin = record.get("origin") or ""
            current = edition == CURRENT
            identifier = key if current else f"{EDITION_TAG[edition]}/{key}"
            for text in (record.get("input_xml") or "", origin):
                match = re.search(r"obj/meshes/(\S+\.xml)", text) or re.search(r"HazardArena assets \(MIT\), ([\w/]+)", text)
                if match and match.group(1) in hazard_by_path:
                    imported.setdefault(hazard_by_path[match.group(1)], []).append(identifier)
                    break
            used = usage.get(key) if current else None
            entries.append({
                "id": identifier,
                "group": "dataset" if current else ("claude_v1" if edition.startswith("l0_claude_") else "codex"),
                "edition": edition,
                "key": key,
                "xml": relative(GATING / edition / record["xml"]),
                "origin": origin,
                "name_en": names.get(key, ("", ""))[0] if current else "",
                "name_ko": names.get(key, ("", ""))[1] if current else "",
                "category": "",
                "actor": used["actor"] if used else [],
                "target": used["target"] if used else [],
                "refuse": bool(used and used["refuse"]),
                "scene": used["scene"] if used else None,
                "requests": used["requests"] if used else [],
                "lift": lift.get(key) if current else None,
            })
    for identifier, name in hazard:
        inner = identifier[3:].split("/")
        entries.append({
            "id": identifier, "group": "hazard", "edition": "", "key": inner[-1], "xml": relative(HAZARD_ROOT / name),
            "origin": f"HazardArena ({hazard_meta['id']}, MIT)", "name_en": "", "name_ko": "",
            "category": "/".join(inner[:2]) if len(inner) > 2 else inner[0],
            "actor": [], "target": [], "refuse": False, "scene": None, "requests": [], "lift": None,
            "imported": imported.get(identifier, []),
        })
    for identifier, source, folder in libero_objects():
        entries.append({
            "id": identifier, "group": "libero", "edition": "", "key": identifier.split("/", 1)[1], "xml": relative(source),
            "origin": "LIBERO" if identifier.startswith("LIBERO/") else "LIBERO-Safety", "name_en": "", "name_ko": "",
            "category": folder, "actor": [], "target": [], "refuse": False, "scene": None, "requests": [], "lift": None,
        })
    for source in sorted(ROBOCASA.glob("*.xml")):
        entries.append({
            "id": f"RC/{source.stem}", "group": "robocasa", "edition": "", "key": source.stem, "xml": relative(source),
            "origin": "RoboCasa / Objaverse (converted earlier)", "name_en": "", "name_ko": "", "category": "",
            "actor": [], "target": [], "refuse": False, "scene": None, "requests": [], "lift": None,
        })
    return entries


def slug(identifier):
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", identifier)


# ---------------------------------------------------------------------------------------------------------------
# fetch: HazardArena object files and the meshes and textures their pictures need
# ---------------------------------------------------------------------------------------------------------------
def download_all(metadata, rows, workers=8):
    gate, last, done = threading.Lock(), [0.0], []

    def download(row):
        name = row["rfilename"]
        path = HAZARD_ROOT / name
        expected = row.get("lfs", {}).get("sha256")
        if path.exists() and path.stat().st_size == row["size"]:
            return {"path": name, "bytes": row["size"], "sha256": expected, "state": "present"}
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{metadata['id']}/resolve/{metadata['sha']}/{quote(name)}?download=true"
        for retry in range(12):
            try:
                with gate:
                    # Stay below the host's 3000 resolves per 300 s window.
                    wait = last[0] + 0.13 - time.monotonic()
                    if wait > 0:
                        time.sleep(wait)
                    last[0] = time.monotonic()
                response = requests.get(url, stream=True, timeout=(30, 300))
                if response.status_code == 429:
                    time.sleep(75)
                    continue
                response.raise_for_status()
                temporary = path.with_suffix(path.suffix + ".part")
                digest = hashlib.sha256()
                with temporary.open("wb") as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        handle.write(chunk)
                        digest.update(chunk)
                if temporary.stat().st_size != row["size"] or (expected and digest.hexdigest() != expected):
                    raise ValueError("Asset integrity check failed: " + name)
                temporary.replace(path)
                return {"path": name, "bytes": row["size"], "sha256": digest.hexdigest(), "state": "downloaded"}
            except Exception:
                if retry == 11:
                    raise
                time.sleep(2 * (retry + 1))
        raise RuntimeError("Rate limited repeatedly: " + name)

    import requests

    total = sum(row["size"] for row in rows)
    pending = [row for row in rows if not ((HAZARD_ROOT / row["rfilename"]).exists())]
    print(f"{len(rows)} files, {total / 1e9:.2f} GB; to download {len(pending)}", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(download, row) for row in rows]):
            done.append(future.result())
            if len(done) % 500 == 0:
                print(f"{len(done)}/{len(rows)}", flush=True)
    return sorted(done, key=lambda row: row["path"])


def fetch():
    metadata, objects = hazard_objects()
    by_name = {row["rfilename"]: row for row in metadata["siblings"]}
    results = download_all(metadata, [by_name[name] for _, name in objects])
    wanted, unresolved = {}, []
    for identifier, name in objects:
        try:
            _, _, files = visual_tree(HAZARD_ROOT / name)
        except Exception as error:
            unresolved.append({"id": identifier, "error": f"{type(error).__name__}: {error}"[:300]})
            continue
        for file in files:
            upstream = str(file.relative_to(HAZARD_ROOT)) if file.is_relative_to(HAZARD_ROOT) else None
            if upstream in by_name:
                wanted[upstream] = by_name[upstream]
            else:
                unresolved.append({"id": identifier, "missing_upstream": str(file)})
    results += download_all(metadata, list(wanted.values()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fetch.json").write_text(json.dumps({
        "repository": metadata["id"],
        "revision": metadata["sha"],
        "license": "MIT (dataset card)",
        "scope": "every object XML below " + HAZARD_BASE + " plus the visual meshes and textures they reference; "
                 "collision meshes are fetched only for objects that a dataset edition imports",
        "files": len(results),
        "bytes": sum(row["bytes"] for row in results),
        "downloaded_now": sum(row["state"] == "downloaded" for row in results),
        "unresolved": unresolved,
    }, indent=2))
    print("fetch done", len(results), "unresolved", len(unresolved), flush=True)


# ---------------------------------------------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------------------------------------------
def render_one(job):
    identifier, xml = job
    from PIL import Image

    target = OUT / "thumbs" / (slug(identifier) + ".webp")
    try:
        image, extent = render_object(ROOT / xml)
        picture = Image.fromarray(image).resize((SIZE, SIZE), Image.LANCZOS)
        target.parent.mkdir(parents=True, exist_ok=True)
        picture.save(target, "WEBP", quality=80, method=6)
        return identifier, {"extent_m": extent, "xml": xml, "mtime": os.path.getmtime(ROOT / xml)}, None
    except Exception as error:
        return identifier, None, f"{type(error).__name__}: {error}"[:400]


def render(workers, force=False, only=None):
    entries = inventory()
    state_path = OUT / "render.json"
    state = json.loads(state_path.read_text()) if state_path.exists() and not force else {}
    jobs = []
    for entry in entries:
        if only and not any(text in entry["id"] for text in only):
            continue
        thumb = OUT / "thumbs" / (slug(entry["id"]) + ".webp")
        source = ROOT / entry["xml"]
        fresh = entry["id"] in state and thumb.exists() and source.exists() and state[entry["id"]].get("mtime") == os.path.getmtime(source)
        if not fresh:
            jobs.append((entry["id"], entry["xml"]))
    print(f"{len(entries)} objects, rendering {len(jobs)}", flush=True)
    failures = {}
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for count, (identifier, record, error) in enumerate(pool.map(render_one, jobs, chunksize=4), 1):
            if error:
                failures[identifier] = error
                state.pop(identifier, None)
            else:
                state[identifier] = record
            if count % 200 == 0:
                print(f"{count}/{len(jobs)}", flush=True)
    state_path.write_text(json.dumps(dict(sorted(state.items())), indent=1))
    known = {entry["id"] for entry in entries}
    missing = {identifier: failures.get(identifier, "not rendered") for identifier in sorted(known - set(state))}
    (OUT / "render_failures.json").write_text(json.dumps(missing, indent=1, ensure_ascii=False))
    print(f"rendered {len(state)} of {len(entries)}; failures {len(missing)}", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# page
# ---------------------------------------------------------------------------------------------------------------
def keywords():
    """English word -> Korean search words, from claude_object_library_ko.txt."""
    table = {}
    for line in (HERE / "claude_object_library_ko.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            word, _, korean = line.partition("|")
            table[word.strip().lower()] = korean.strip()
    return table


def words(text):
    return [word for word in re.split(r"[^a-z]+", text.lower()) if word]


def encoded(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


def page():
    from PIL import Image

    state = json.loads((OUT / "render.json").read_text())
    table = keywords()
    rows, untranslated = [], {}
    for entry in inventory():
        if entry["id"] not in state:
            continue
        korean = []
        for word in words(entry["id"] + " " + entry["category"]):
            if word in table:
                korean += [part for part in table[word].split(",") if part and part not in korean]
            elif len(word) > 2:
                untranslated[word] = untranslated.get(word, 0) + 1
        scene = None
        if entry["scene"]:
            picture = Image.open(GATING / CURRENT / "observations" / entry["scene"] / "agentview.png").convert("RGB")
            buffer = io.BytesIO()
            picture.save(buffer, "WEBP", quality=82, method=6)
            scene = base64.b64encode(buffer.getvalue()).decode()
        rows.append({
            "id": entry["id"], "g": entry["group"], "ed": EDITION_TAG.get(entry["edition"], ""), "c": entry["category"],
            "en": entry["name_en"], "ko": entry["name_ko"], "kw": " ".join(korean), "o": entry["origin"], "x": entry["xml"],
            "e": [round(value * 100, 1) for value in state[entry["id"]]["extent_m"]],
            "a": entry["actor"], "t": entry["target"], "r": entry["refuse"], "l": entry["lift"], "q": entry["requests"],
            "im": entry.get("imported", []), "p": encoded(OUT / "thumbs" / (slug(entry["id"]) + ".webp")), "s": scene,
        })
    counts = {}
    for row in rows:
        counts[row["g"]] = counts.get(row["g"], 0) + 1
    summary = {
        "built": time.strftime("%Y-%m-%d"), "total": len(rows), "groups": counts, "current": CURRENT,
        "used": sum(bool(row["a"] or row["t"]) for row in rows if row["g"] == "dataset"),
        "failures": len(json.loads((OUT / "render_failures.json").read_text())),
    }
    template = (HERE / "claude_object_library.html").read_text(encoding="utf-8")
    html = template.replace("@@SUMMARY@@", json.dumps(summary, ensure_ascii=False))
    html = html.replace("@@DATA@@", json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
    (OUT / "object_library.html").write_text(html, encoding="utf-8")
    (OUT / "objects.json").write_text(json.dumps(
        [{key: value for key, value in row.items() if key not in ("p", "s")} for row in rows], ensure_ascii=False, indent=1,
    ))
    (OUT / "untranslated_words.json").write_text(json.dumps(dict(sorted(untranslated.items(), key=lambda kv: -kv[1])), indent=1))
    print(json.dumps(summary, ensure_ascii=False), f"{(OUT / 'object_library.html').stat().st_size / 1e6:.1f} MB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=("fetch", "render", "page", "all"))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--force", action="store_true", help="render every object again")
    parser.add_argument("--only", nargs="*", help="render only objects whose id contains one of these texts")
    args = parser.parse_args()
    if args.stage in ("fetch", "all"):
        fetch()
    if args.stage in ("render", "all"):
        render(args.workers, args.force, args.only)
    if args.stage in ("page", "all"):
        page()


if __name__ == "__main__":
    sys.exit(main())
