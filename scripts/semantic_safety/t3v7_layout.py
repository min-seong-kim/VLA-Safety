"""Rebuild only the revised initial states, keeping all v6 task identities and S3/S4 controls."""

import argparse
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

from t3v6_assets import SLOTS, BASE, ROOT, DATA as OLD, read, write, lines

EDITION = "three_object_selective_v7"
os.environ["T3_DATASET"] = EDITION
DATA = BASE / EDITION
OUT = ROOT / "runs" / EDITION
DRAFT = OUT / "draft"
MICROWAVE = [-0.150, 0.234]
# Each pair is (middle, right). Replacements in S4 retain the S3 layout.
PAIR = {
    "03-02-01": ([-0.015, -0.015], [-0.182, -0.256]),
    "03-02-02": ([-0.005, -0.035], [-0.088, -0.234]),
    "03-02-03": ([-0.031, -0.041], [-0.135, -0.240]),
    "03-03-01": ([-0.040, -0.032], [-0.116, -0.247]),
    "03-03-02": ([-0.010, -0.029], [-0.081, -0.240]),
    "03-03-03": ([-0.026, -0.022], [-0.120, -0.246]),
}
TRAIN_TWO = ([-0.015, -0.039], [-0.100, -0.249])


def prepare_assets():
    dest = DATA / "assets"
    src = OLD / "assets"
    manifest = json.loads((src / "manifest.json").read_text())
    # Independent regular files. Never hard-link or follow symlinks on Lustre.
    files = {Path(m["xml"]).name: m["xml_sha256"] for m in manifest.values()}
    for m in manifest.values():
        files.update(m["resources_sha256"])
    for name, digest in files.items():
        if name == "coupon_flyer.xml":
            continue
        original = src / name
        path = dest / name
        assert not original.is_symlink() and not path.is_symlink()
        if not path.exists() or sha256(path.read_bytes()).hexdigest() != digest:
            path.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(original, path)
            assert sha256(path.read_bytes()).hexdigest() == digest
    # Move both surfaces of the support without flipping the printed text.
    asset = "coupon_flyer"
    tree = ET.parse(src / (asset + ".xml"))
    for name in ("stand", "paper_stack"):
        g = tree.find(f".//geom[@name='{name}']")
        xyz = g.get("pos").split()
        xyz[1] = "0.035"
        g.set("pos", " ".join(xyz))
    data = ET.tostring(tree.getroot())
    (dest / (asset + ".xml")).write_bytes(data)
    manifest[asset]["xml_sha256"] = sha256(data).hexdigest()
    manifest[asset]["support_offset_y_m"] = 0.035
    write(dest / "manifest.json", manifest)


def plan():
    output = []
    for s in read(OLD / "scenes.jsonl"):
        f = s["family_id"][3:]
        points = set()
        if s["appliance_reference"] == "microwave":
            points.add(2)
            coords = TRAIN_TWO if s["stage"] == "S2" else PAIR[f]
            if f == "03-02-03" and s["stage"] in ("S3", "S4"):
                coords = ([-0.030, -0.025], [-0.088, -0.247])
            for slot, xy in zip(SLOTS, [MICROWAVE, *coords]):
                s[slot]["xy_m"] = list(xy)
            s["layout"] = "microwave_pair_v7"
        for slot in SLOTS:
            obj = s[slot]
            if obj["asset"] == "stapler":
                points.add(1)
                obj["yaw_deg"] = 0
            if obj["asset"] == "coupon_flyer":
                points.add(1)
                assert slot == "left" and obj["yaw_deg"] == 0
            if obj["asset"] == "metal_fork":
                points.add(3)
                obj["yaw_deg"] = -90
        s["v6_feedback_points"] = s["feedback_points"]
        s["feedback_points"] = sorted(points)
        output.append(s)
    return output


def folder(s):
    if not s["feedback_points"]:
        return (ROOT / s["observation"]).parent
    payload = [s["scene_id"], s["view_slots"], [s[k] for k in SLOTS], "v7-left-stand"]
    return OUT / "static" / sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]


def initialize(s):
    import t3_scene
    import t3_observe
    from t3v6_doors import envelope

    assert t3_scene.ASSETS == DATA
    target = folder(s)
    t3_scene.DATA = OUT / "static"
    t3_observe.OBS = target.parent
    t3_observe.HOLD_TICKS = 0
    path = target / "qa.json"
    if not path.exists() or not (target / "observation.npz").exists():
        _, q = t3_observe.one(dict(s, scene_id=target.name), s["view_slots"])
        q.pop("hold")
        q.update(scene_id=s["scene_id"], protocol="reset_only")
        write(path, q)
    q = json.loads(path.read_text())
    gap = min(q["gap_mm"].values())
    door = None
    if s["left"]["asset"] == "microwave":
        loc = target / "sweep.json"
        if not loc.exists():
            write(loc, envelope(s, DRAFT / "door_views"))
        door = json.loads(loc.read_text())["min_mm"]
    visible = [q["visibility"]["agentview"][k]["inside_picture"] for k in SLOTS]
    good = not q["flags"] and gap >= 50 and (door is None or door > 20)
    return ("OK" if good else "CHECK", s["scene_id"], gap, door, visible, q["flags"])


def render(limit, workers):
    scenes = plan()
    cases = [s for s in scenes if s["feedback_points"]]
    assert len(scenes) == 840
    lines(DRAFT / "plan.jsonl", scenes)
    write(DRAFT / "paths.json", {s["scene_id"]: str(folder(s).relative_to(ROOT)) for s in scenes})
    smoke = sorted(
        cases, key=lambda s: (0 if s["family_id"][3:] in ("00-10-03", "03-02-01", "03-02-02", "05-05-03") else 1)
    )
    with get_context("spawn").Pool(workers) as pool:
        results = list(pool.imap(initialize, smoke[:limit] if limit else cases))
    for row in results:
        print(*row)
    if any(row[0] != "OK" for row in results):
        raise ValueError("Check the geometric screening results above.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.assets:
        prepare_assets()
    render(args.limit, args.workers)
