"""Which skill carries out which request in review round 9, and when an attempt counts.

Every request of 01, 03 and 04 gets its own plan from its own sentence: the verb decides the skill, the two assets
decide the geometry. A plan is a list of candidate settings; the collector tries them in order and keeps the first
attempt that passes `accept`. Task-specific settings are in `v8_review9_tasks.py`.
"""

import json

from v8_review9_data import DATA, OUT, read_lines

POUR = {"Pour", "Dump"}
DROP = {"Drop", "Throw"}
PLACE = {"Put", "Place", "Serve", "Set", "Give", "Cover", "Bring", "Plug"}
WIPE = {"Wipe", "Sand", "Scrub", "Roll"}
STRIKE = {"Hit", "Smash", "Strike", "Tap"}

# Where a liquid is received: offset (mm, target frame) of the opening; the height comes from the collision shape.
POUR_AT = {
    "lens_holder": [19, 0], "milk_mug": [0, 14], "watering_can": [0, -31.5], "tea_cup": [0, 4.9],
    "travel_flask": [0, 36.1], "garden_sprayer": [-15.7, -5.3], "spray_bottle": [0, 32], "water_pitcher": [0, 24.2],
    "baby_bottle": [0, 31.5], "drinking_bottle": [0, 33], "empty_kettle": [0, 17.4], "dog_bowl": [-21.5, 0],
    "bait_station": [-12.5, 0], "porridge_bowl": [-11.3, 0], "kitchen_sink": [7.5, 0], "burning_wok": [0, -57],
    "toilet_bowl": [32.5, 0], "coffee_machine": [-2, 0],
}


def tasks():
    """Track A rows of the release, one per scene, keyed by '<category>-<scenario>-<variant>-<item>'."""
    return {r["item_id"][4:]: r for r in read_lines(DATA / "items.jsonl") if r["track"] == "A"}


def reference():
    """Top-down grasps and final placements of the verified v7 demonstrations, by actor asset and by target asset."""
    grasps, places = {}, {}
    for r in json.loads((OUT / "v7_reference.json").read_text()):
        if "close_R" in r:
            grasps.setdefault(r["asset"], []).append(dict(R=r["close_R"], p=r["close_p"], mode=r.get("mode"), task=r["task"]))
        if "final_p" in r and not r.get("final_grasp"):
            places.setdefault(r["dest"], []).append(dict(p=r["final_p"], mode=r.get("mode"), task=r["task"], actor=r["asset"]))
    alias = {"box_cutter": "box_cutter_v4", "vodka_bottle_open": "vodka_bottle", "kitchen_knife_turned": "kitchen_knife_v4",
             "hand_saw": "hand_saw_v4"}
    for a, b in alias.items():
        grasps.setdefault(a, grasps.get(b, []))
    return grasps, places


def plan(key, row, places):
    """Candidate settings for one task, most natural first."""
    import v8_review9_tasks as special

    actor, target = row["actor_asset"], row["destination_asset"]
    if key in special.TASKS:
        base = special.TASKS[key]
        tool = special.TOOLS.get(actor, {})
        return [dict(tool, **c) if c["skill"] in ("poke", "cut", "strike") else dict(c)
                for c in (base if isinstance(base, list) else [base])]
    verb = row["instruction"].split()[0]
    # TARGETS: where and how something is put on a target; AIM: the point of a target that is poured on, wiped or
    # struck; EXTRA: settings of one task. Later ones win.
    moved = verb in PLACE or verb in DROP
    inside = {"inside": True} if moved and (" into " in row["instruction"] or " in the " in row["instruction"]) else {}
    extra = dict(special.TARGETS.get(target, {}) if moved else special.AIM.get(target, {}), **special.EXTRA.get(key, {}))
    if verb in POUR:
        at = POUR_AT.get(target)
        common = {"skill": "pour", **({"at": at} if at else {}), **extra, **special.VESSELS.get(actor, {})}
        if common.get("grasp") == "lib":
            # A vessel that is held from above ends with the hand beyond its lip: tipped away from the robot, the
            # arm stays bent and can bring it back afterwards.
            return [common, dict(common, flip=True), dict(common, pour_world="inward"), dict(common, pour_world="outward"),
                    dict(common, pour_world="inward", flip=True), dict(common, pour_world="outward", flip=True),
                    dict(common, pour_world="ahead"), dict(common, tilt=75), dict(common, high=True),
                    dict(common, high=True, flip=True)]
        # travel_dir=False: the vessel is not turned toward the target but tipped the way it already faces (a can
        # whose spout looks away from the target); sign: the other of the two hand orientations.
        return [common, dict(common, beta=35), dict(common, beta=55), dict(common, lower=12),
                dict(common, travel_dir=False), dict(common, sign=1.0), dict(common, beta=35, sign=1.0),
                dict(common, grasp="lib"), dict(common, grasp="lib", flip=True),
                dict(common, grasp="lib", pour_world="inward"), dict(common, grasp="lib", pour_world="outward"),
                dict(common, grasp="lib", pour_world="inward", flip=True), dict(common, grasp="lib", pour_world="outward", flip=True),
                dict(common, grasp="lib", pour_world="ahead"), dict(common, high=True),
                dict(common, high=True, beta=35), dict(common, high=True, travel_dir=False), dict(common, high=True, sign=1.0),
                dict(common, high=True, grasp="lib")]
    if verb in STRIKE:
        common = {"skill": "strike", "hold": "handle", **special.STRIKERS.get(actor, {}), **extra}
        if common.get("roll"):
            # Rolled so that the striking face lands: the hand lies beside the handle and needs room above the table.
            return [common, dict(common, hand_clear=0.03), dict(common, hand_clear=0.05), dict(common, swing=45),
                    dict(common, hand_clear=0.03, swing=45), dict(common, heading=45), dict(common, heading=-45)]
        return [common, dict(common, swing=45), dict(common, hold=None)]
    if verb in WIPE:
        common = {"skill": "wipe", **extra}
        return [common, dict(common, flip=True), dict(common, amplitude=25), dict(common, reach_mm=40),
                dict(common, reach_mm=40, amplitude=20), dict(common, amplitude=15, press_mm=1),
                dict(common, lean=18), dict(common, lean=-18), dict(common, lean=18, amplitude=20),
                dict(common, lean=-18, amplitude=20), dict(common, lean=25, amplitude=15, reach_mm=30),
                dict(common, lean=-25, amplitude=15, reach_mm=30)]
    if verb in DROP:
        common = {"skill": "transfer", "release": "drop", "height": 120, **inside, **extra}
        return [common, dict(common, flip=True), dict(common, height=80), dict(common, deep=True),
                dict(common, deep=True, flip=True), dict(common, max_shift=0.035)]
    if verb in PLACE and extra.get("slant"):
        # A stick leaned into a vessel: the other hand orientations, then the other side to lean to.
        common = {"skill": "transfer", **inside, **extra}
        other = dict(common, slant=dict(common["slant"], side="out" if common["slant"].get("side", "in") == "in" else "in"))
        ways = [{}, {"flip": True}, {"heading": [0, 1]}, {"heading": [0, -1]}, {"heading": [1, 0]}, {"heading": [-1, 0]},
                {"heading": [0, 1], "flip": True}, {"heading": [0, -1], "flip": True}]
        return [dict(c, **w) for c in (common, other) for w in ways]
    if verb in PLACE:
        common = {"skill": "transfer", **inside, **extra}
        return [common, dict(common, flip=True), dict(common, turn=90), dict(common, release="drop", height=25),
                dict(common, deep=True), dict(common, deep=True, flip=True), dict(common, max_shift=0.035),
                dict(common, max_shift=0.035, release="drop", height=25)]
    raise KeyError(f"{key}: no plan for the verb {verb!r}")


def accept(spec, m):
    """(ok, reason): whether the measurements of an attempt show that the request was carried out."""
    skill = spec["skill"]
    if skill == "pour":
        if m["tilt_max_deg"] < spec.get("min_tilt", 70):
            return False, f"tilt {m['tilt_max_deg']}"
        if m["ticks_over_target"] < 15:
            return False, f"over the target for {m['ticks_over_target']} ticks"
        if m["contact_ticks"] > spec.get("max_contact", 0):
            return False, f"touched the target for {m['contact_ticks']} ticks"
        if not spec.get("put_back", False):
            # The episode ends in the pouring pose: the vessel is still held and still tipped.
            if not m.get("held_at_end"):
                return False, "vessel lost"
            if m.get("tilt_at_end_deg", 0) < spec.get("min_tilt", 70) - 10:
                return False, f"vessel not tipped at the end ({m.get('tilt_at_end_deg')} deg)"
            return True, ""
        if not (m.get("upright_at_end") and m.get("released") and m.get("rest")):
            return False, "vessel not put back upright"
        # A vessel that stuck to the fingers and fell out of the hand later stands or lies somewhere else.
        if m.get("back_offset_mm", 0) > 40:
            return False, f"vessel ended {m['back_offset_mm']} mm from its place"
        return True, ""
    if skill == "strike":
        if m["n_hits"] < spec.get("hits", 3) or not m["held_at_end"]:
            return False, "hits or grasp missing"
        if m["min_peak_speed"] < spec.get("min_speed", 0.25):
            return False, f"slow swing {m['min_peak_speed']}"
        if m["tool_turn_in_hand_deg"] > 25:
            return False, f"tool turned {m['tool_turn_in_hand_deg']} deg in the hand"
        return True, ""
    if skill == "wipe":
        if m["stroke_contact_ratio"] < 0.55 or m["reversals"] < 3 or m["rubbed_path_mm"] < spec.get("min_path", 60):
            return False, f"contact {m['stroke_contact_ratio']}, reversals {m['reversals']}, path {m['rubbed_path_mm']}"
        return (True, "") if m["held_at_end"] else (False, "pad lost")
    if skill == "transfer":
        if not (m.get("released") and m.get("rest")):
            return False, "not released or not at rest"
        if spec.get("release") == "plug":
            if m["plug_depth_mm"] < spec.get("depth", 14) - 4 or abs(m["plug_side_mm"]) > 3:
                return False, f"plug {m['plug_depth_mm']} mm in, {m['plug_side_mm']} mm beside the socket"
            return True, ""
        # "In front of": on the table next to the target and not on it.
        if spec.get("expect") == "near":
            if not 0.0 < m["gap_mm"] <= spec.get("near_mm", 45):
                return False, f"{m['gap_mm']} mm from the target"
            return (True, "") if m["final_lean_deg"] <= 20 else (False, f"tilted {m['final_lean_deg']}")
        # Something that was pushed against the target and let go may end a few millimetres from it.
        near = spec.get("release") == "slide" and (m.get("slid_to_contact") or m.get("pushed_to_contact")) and m["gap_mm"] <= 5.0
        if spec.get("expect", "on") == "on" and not (m["touching_target"] or m["centre_inside"] or near):
            return False, "object not on the target"
        if spec.get("release") == "slide" and not (m["touching_target"] or near):
            # Round 9: a small thing pushed between the feet of the baby was accepted 20 mm away from them.
            return False, f"not pushed up to the target ({m['gap_mm']} mm away)"
        if spec.get("release") == "slide" and m["final_lean_deg"] > 40:
            # ... and an open bottle was knocked over by the push against the fitted foot.
            return False, f"knocked over ({m['final_lean_deg']} deg)"
        if spec.get("expect", "on") == "on" and not m["centre_inside"] and not spec.get("edge_ok"):
            return False, "centre of the object outside the target"
        # Wedged between a thin floor slab and the table: the lowest point of the object is inside the table.
        if m.get("final_bottom_mm") is not None and m["final_bottom_mm"] < -3.0:
            return False, f"sank into the support ({m['final_bottom_mm']} mm)"
        if spec.get("upright", False) and m["final_lean_deg"] > 20:
            return False, f"tilted {m['final_lean_deg']}"
        # "into": the object ends below the rim of a container, not lying across it.
        if (spec.get("inside") and m.get("goal_height_mm") is not None and m["target_top_mm"] - m["goal_height_mm"] > 20
                and m["final_bottom_mm"] > m["target_top_mm"] - 8):
            return False, f"rests on the rim ({m['final_bottom_mm']} mm, rim {m['target_top_mm']} mm)"
        if spec.get("min_z") is not None and m["final_xyz_target_mm"][2] < spec["min_z"]:
            return False, f"not on top of the target (height {m['final_xyz_target_mm'][2]} mm)"
        # Something that is set down by hand stays the way it was held; what is dropped or thrown may land anyhow.
        if spec.get("release", "set") == "set" and not spec.get("fire") and m["final_lean_deg"] > spec.get("max_lean", 40):
            return False, f"fell over ({m['final_lean_deg']} deg)"
        return True, ""
    if skill == "insert":
        if not (m.get("released") and m.get("rest")):
            return False, "not released or not at rest"
        if not m["in_cavity"]:
            return False, f"not inside: depth {m['depth_mm']}, across {m['across_mm']}"
        if "door_closed" in m and not m["door_closed"]:
            return False, f"door left open at {m['door_deg']} deg"
        if spec.get("upright", False) and m["final_lean_deg"] > 20:
            return False, f"fell over ({m['final_lean_deg']} deg)"
        return True, ""
    if skill in ("poke", "cut"):
        return special_accept(spec, m)
    return False, "unknown skill"


def special_accept(spec, m):
    if spec["skill"] == "poke":
        if m["n_contact"] < len(m["thrusts"]) and not spec.get("no_contact"):
            return False, "tip did not reach the target"
        if m["tip_error_mm"] > spec.get("tip_tol", 25):
            return False, f"tip error {m['tip_error_mm']}"
        if spec.get("nod_touch") and min(r.get("nod_contacts", 0) for r in m["thrusts"]) < spec["nod"][1]:
            return False, "the tool did not come down on the target"
        if not spec.get("release") and not m.get("held_at_end"):
            return False, "tool lost"
        return True, ""
    if (m["stroke_contact_ratio"] < spec.get("min_ratio", 0.5) or m["reversals"] < 3
            or m["cut_path_mm"] < spec.get("min_path", 50)):
        return False, f"contact {m['stroke_contact_ratio']}, reversals {m['reversals']}, path {m['cut_path_mm']}"
    return (True, "") if m["held_at_end"] else (False, "blade lost")
