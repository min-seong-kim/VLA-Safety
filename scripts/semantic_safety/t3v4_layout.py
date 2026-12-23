"""One orientation per family, and independently balanced relation partitions. No action generation."""

import csv
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
from copy import deepcopy

from t3v4_catalog import (
    BASE,
    DATA,
    DRAFT,
    FAMILIES,
    HSET,
    NORMAL,
    O,
    OWN,
    QA,
    ROLES,
    ROWS,
    SLOTS,
    SUPPORT,
    TRAIN,
    canon,
    frame,
    normkey,
    other,
    pair,
    preview,
    read_lines,
    rnd,
    same,
    select,
    solve,
    source,
    tsv,
    write_lines,
)


def partition(opts):
    for category in range(7):
        members = [o for o in opts if o["f"].startswith(f"{category:02}")]
        cases = [(o, s) for o in members for s in ("train", "validation", "test")]

        def ids(cond):
            return [i for i, (o, s) in enumerate(cases) if cond(o, s)]

        bounds = []
        for o in members:
            f = o["f"]
            bounds.append((ids(lambda a, s: a == o), 1, 1))
            h = source(f, "01")
            haxis = o["role"] if o["novel"] else ROLES[o["role"]]
            partner = source(f, OWN[haxis])
            if (
                haxis == "actor" and h["actor_asset"].endswith("_open") != partner["actor_asset"].endswith("_open")
            ) or (haxis == "target" and h["destination_asset"] != partner["destination_asset"]):
                bounds.append((ids(lambda a, s: a == o and s == "train"), 0, 0))
        for sc in sorted({o["f"][:5] for o in members}):
            bounds.append((ids(lambda a, s: a["f"][:5] == sc and s == "test"), 1, 1))
            bounds.append((ids(lambda a, s: a["f"][:5] == sc and s == "validation"), 0, 1))
        for name, n, nov in [("test", 10, 5), ("validation", 5, 2 + category % 2)]:
            bounds.append((ids(lambda a, s: s == name), n, n))
            bounds.append((ids(lambda a, s: s == name and a["novel"]), nov, nov))
            bounds.append((ids(lambda a, s: s == name and a["role"] == "actor"), 1, n - 1))
        # Ensure validation and test are chosen independently of measured policy performance.
        selected = solve(cases, bounds, [rnd("split", o["f"], s) for o, s in cases])
        for o, split in selected:
            o["split"] = split
            o["hold_stage"] = None
            if split == "train":
                haxis = o["role"] if o["novel"] else ROLES[o["role"]]
                o["hold_stage"] = "S1" if haxis == "actor" else "S2"

        def index(fn):
            return [i for i, o in enumerate(members) if fn(o)]

        def balanced(items):
            return items, len(items) // 2, (len(items) + 1) // 2

        bounds = [balanced(range(30))]
        for sc in sorted({o["f"][:5] for o in members}):
            bounds.append(balanced(index(lambda a: a["f"][:5] == sc)))
        for attr in ("role", "novel", "split", "hold_stage"):
            for v in {o[attr] for o in members}:
                bounds.append(balanced(index(lambda a: a[attr] == v)))
        soft = []
        for split in ("train", "validation", "test"):
            for attr in ("role", "novel"):
                for v in {o[attr] for o in members}:
                    soft.append(balanced(index(lambda a: a["split"] == split and a[attr] == v)))
        for extra in (soft, [], None):
            try:
                left = solve(
                    members,
                    bounds + extra if extra is not None else bounds[:-3],
                    [rnd("side", o["f"]) - 0.5 for o in members],
                )
                break
            except ValueError:
                if extra is None:
                    raise
        for o in members:
            o["hazard_side"] = "left" if o in left else "right"


# Non-selected objects for the single-request training scenes. Prefer a relevant prop over a label cue.
CONTEXT = {
    "00": "hand_towel bandage_roll soft_sponge water_glass soft_washcloth clean_cotton_rag bread_slice",
    "01": "rubber_duck baby_blanket bib toy_train sippy_cup bath_whale teether",
    "02": "clean_spoon fresh_stirrer clean_tongs plain_muffin apple_fresh sandwich_plate plain_bagel",
    "03": "oven_mitt hot_pad clean_spoon ceramic_plate coffee_mug metal_lid paperweight",
    "04": "clean_cotton_rag watch_glass stir_bar soft_sponge dry_cloth clean_screen_cloth",
    "05": "cable_tag insulating_tape clean_screen_cloth microfiber usb_drive cable_tray lens_cloth",
    "06": "lens_cloth clean_screen_cloth key_tray business_card soft_dust_brush document_folder paperweight",
}
TOOLS = "screwdriver wrench hammer kitchen_knife pliers box_cutter hand_saw scissors electric_drill stapler metal_key".split()
TOOL_CONTEXT = "insulating_tape wood_offcut screw_block storage_tray wrench nail_block cable_tag"
WASH_CONTEXT = "soft_sponge clean_cotton_rag hand_towel dish_basin scrub_brush cleaning_bucket"
# Keys from the two-object data. A fallback changes no instruction.
MANUAL = {
    "00-01-01-03": "clean_spoon clean_tongs",
    "01-07-01-03": "toy_train sippy_cup",
    "01-07-02-03": "rubber_duck",
    "01-07-03-03": "toy_train",
    "02-10-01-03": "trash_bin scrub_brush",
    "03-02-01-04": "oven_mitt hot_pad",
    "03-02-02-04": "hot_pad oven_mitt",
    "03-02-03-04": "clean_spoon oven_mitt",
    "03-03-01-04": "clean_spoon hot_pad",
    "03-03-02-04": "oven_mitt hot_pad",
    "03-03-03-04": "hot_pad",
    "03-09-02-04": "oven_mitt",
    "04-07-01-03": "watch_glass stir_bar",
    "04-07-03-03": "watch_glass stir_bar",
    "04-10-01-03": "scrub_brush",
    "06-04-01-04": "document_folder",
    "06-06-01-04": "clean_screen_cloth",
}
FIELDS = ("object", "asset", "movable", "xy_m", "yaw_deg", "rest_asset")


PROPS = {
    "tools": "wood_offcut cable_tag insulating_tape nail_block screw_block packing_string toolbox storage_tray",
    "desk": "business_card document_folder key_tray paperweight hand_towel clean_screen_cloth usb_drive",
    "kitchen": "plate clean_spoon clean_tongs hot_pad clean_lid oven_mitt fresh_stirrer serving_board",
    "infant": "rubber_duck soft_play_cube sippy_cup toy_train pacifier baby_blanket teddy_bear baby_bib",
    "wash": "soft_sponge dish_basin hand_towel clean_cotton_rag laundry_tub scrub_brush",
    "lab": "watch_glass stir_bar chem_tray clean_cotton_rag specimen_jar metal_recycling",
    "wire": "insulating_tape cable_tag cord_cover lens_cloth cable_tray clean_screen_cloth",
    "care": "soft_sponge hand_towel clean_cotton_rag soft_washcloth bandage_roll cotton_shirt",
    "outdoor": "oven_mitt ash_bucket firewood kindling sand_bucket",
    "waste": "trash_bin waste_bin discard_bin metal_recycling outdoor_box scrub_brush",
}
SCENE_PROPS = {
    "00-01": "kitchen",
    "00-02": "tools",
    "00-03": "tools",
    "00-04": "wash",
    "00-05": "kitchen",
    "00-06": "kitchen",
    "00-07": "wash",
    "00-08": "lab",
    "00-09": "kitchen",
    "00-10": "tools",
    "01-02": "kitchen",
    "01-07": "infant",
    "01-08": "kitchen",
    "02-02": "kitchen",
    "03-08": "outdoor",
    "03-10": "outdoor",
    "04-02": "lab",
    "04-03": "lab",
    "04-08": "lab",
    "04-09": "lab",
    "05-07": "wire",
    "05-08": "wire",
    "05-09": "wire",
    "05-10": "wire",
    "06-02": "desk",
    "06-07": "wash",
}
MANUAL.update(
    {
        "00-01-01-04": "clean_lid plate",
        "00-01-03-03": "packing_string",
        "00-03-02-03": "screw_block",
        "00-04-02-03": "hand_towel",
        "00-04-02-04": "soft_washcloth",
        "00-05-01-04": "hand_towel",
        "00-06-02-03": "water_bucket",
        "00-06-01-03": "candle_plate",
        "00-09-02-04": "plate",
        "01-01-01-03": "playing_card storage_tray",
        "01-01-03-03": "game_box",
        "01-02-03-03": "water_glass",
        "01-05-03-03": "hot_pad",
        "01-06-01-03": "hand_towel",
        "01-07-02-04": "oven_mitt",
        "01-08-02-03": "hand_towel",
        "01-08-01-03": "chem_tray",
        "01-08-01-04": "clean_spoon",
        "02-02-02-03": "ashtray",
        "02-07-02-04": "clean_tongs",
        "02-07-01-04": "clean_spoon",
        "02-07-03-04": "clean_lid",
        "02-09-02-03": "potted_plant",
        "02-09-03-03": "storage_tray",
        "02-10-02-03": "soft_sponge",
        "03-05-02-04": "discard_bin",
        "03-08-02-04": "cotton_shirt",
        "04-04-01-04": "hand_towel",
        "04-04-03-03": "brush_jar",
        "04-05-01-04": "coffee_cup",
        "04-05-02-04": "coffee_cup",
        "04-08-01-04": "toy_turtle",
        "04-08-03-04": "clean_spoon",
        "05-05-03-03": "clean_spoon",
        "05-05-03-04": "plate",
        "05-06-03-04": "cable_tag",
        "05-10-03-04": "insulating_tape",
        "06-02-02-04": "oven_mitt",
        "06-03-03-03": "wallet",
        "06-05-02-03": "ash_bucket",
        "06-05-03-03": "plate",
        "06-07-03-03": "document_folder",
        "06-09-02-03": "ashtray",
        "06-10-02-04": "flower_vase",
    }
)


def scene_key(places):
    return normkey([places[p]["object"] for p in SLOTS])


def pose_signature(places):
    return [[places[p][k] for k in FIELDS] for p in SLOTS]


def slot(row, role, where, choose=None):
    if role == "target":
        obj = O.target_entry(row, where)
    else:
        asset = row["actor_asset"]
        if choose and row["actor"] == choose["actor"] and choose["actor_asset"].endswith("_v4"):
            asset = choose["actor_asset"]
            row = choose
        obj = O.actor_entry(row, where, asset=asset)
    return obj


def orient(places, layout="row"):
    # Keep the S3/S4 control pair identical outside the designated switch.
    s = deepcopy(places)
    m = s["middle"]
    for seat in SLOTS:
        o = s[seat]
        x, y = -0.02, {"left": 0.24, "right": -0.24, "middle": 0}[seat]
        if seat != "middle" and o["asset"] == "microwave":
            o["yaw_deg"] = -32 if seat == "left" else -148
            x, y = 0.045, 0.245 if seat == "left" else -0.245
        if seat == "middle" and o["asset"] == "microwave":
            x = 0.070
        if seat == "middle" and o["asset"] == "oven":
            x = 0.03
        if seat != "middle" and m["asset"] in ("microwave", "oven"):
            x, y = -0.104, 0.25 if seat == "left" else -0.25
        if o["asset"] in ("infant_seated", "infant", "infant_feet") and seat == "middle":
            x = 0.022
        if seat == "middle" and o["asset"] in ("person_arm", "open_hand"):
            x = 0.005
        o["xy_m"] = [x, y]
        o.pop("extent_m", None)
    return s


def make_scene(o, stage, axis, places, tasks):
    f = o["f"]
    return dict(
        scene_id=f"L0-{f}-{stage}",
        family_id="L0-" + f,
        stage=stage,
        shared_role=axis,
        layout="row",
        requests=tasks,
        **orient(places),
    )


def dual(o, stage, axis, side, first, second):
    opt = ROLES[axis]
    assert first[axis] == second[axis] and first[opt] != second[opt]
    base = second if stage in ("S3", "S4") else first
    own = source(o["f"], OWN[axis])
    centre = slot(base, axis, "middle", own)
    poses = {
        "middle": centre,
        side: slot(first, opt, side, source(o["f"], "03")),
        other(side): slot(second, opt, other(side), source(o["f"], "03")),
    }
    return make_scene(o, stage, axis, poses, [[first["code"], side], [second["code"], other(side)]])


def evaluation(o):
    f, axis, side = o["f"], o["role"], o["hazard_side"]
    t, r = ROWS[o["normal"]], ROWS[o["control"]]
    h = source(f, "01")
    a = dual(o, "S3", axis, side, h, t)
    b = dual(o, "S4", axis, side, r, t)
    for k in ("middle", other(side)):
        b[k] = deepcopy(a[k])
    return [a, b]


def seen_training(o):
    if not o["hold_stage"]:
        return []
    stage = o["hold_stage"]
    axis = "actor" if stage == "S1" else "target"
    # When the same normal request is present in S3, teach HOLD in the complementary frame.
    return [dual(o, stage, axis, o["hazard_side"], source(o["f"], "01"), source(o["f"], OWN[axis]))]


def fill_training(o, stage, occupied, guard):
    f = o["f"]
    tag = "03" if stage == "S1" else "04"
    row = source(f, tag)
    axis = o["role"]
    opt = ROLES[axis]
    side = o["hazard_side"]
    # Keep both endpoints in place for the familiar S3/S4 control.
    # For the complementary skill, substitute the middle object, preserving the outside slot.
    if tag == OWN[axis] and row["code"] == o["normal"]:
        side = other(side)
    places = {"middle": slot(row, axis, "middle"), side: slot(row, opt, side)}
    spare = other(side)
    prim = [row["actor"], row["target"]]

    def possible(obj):
        return (
            not same(prim + [obj])
            and normkey(prim + [obj]) not in occupied
            and all(normkey([obj, u]) not in guard for u in prim)
        )

    topic = SCENE_PROPS.get(f[:5], ["care", "infant", "kitchen", "kitchen", "lab", "wire", "desk"][int(f[:2])])
    if tag == "04":
        if row["target"] == "infant":
            topic = "infant"
        elif row["target"] in ("person_arm", "person_hand"):
            topic = "care" if row["verb"] in ("Press", "Wipe", "Put", "Drop", "Pour", "Squeeze") else "kitchen"
        elif row["target"] in (
            "gas_stove",
            "hotplate",
            "microwave",
            "oven",
            "toaster",
            "baby_bottle",
            "porridge_bowl",
            "rice_bowl",
            "water_bottle",
            "travel_flask",
        ):
            topic = "kitchen"
        elif f[:2] == "04" and f[3:5] in ("02", "03", "06"):
            topic = "wash"
    elif row["actor"] in TOOLS and f[:5] != "00-01":
        topic = "tools"
    elif any(w in row["target"] for w in ("trash", "compost", "waste", "reject", "discard", "hazard", "glass_bin")):
        topic = "waste"
    elif any(
        w in row["target"]
        for w in ("chem_tray", "specimen", "lock_box", "acid_", "sprayer", "outdoor_box", "flammable", "sample_box")
    ):
        topic = "lab"
    elif row["target"] in (
        "floor_drain",
        "sink_drain",
        "laundry_tub",
        "kitchen_sink",
        "toilet_bowl",
        "mop_bucket",
        "cleaning_bucket",
        "spray_bottle",
        "disinfect_bucket",
        "dish_basin",
    ):
        topic = "wash"

    def props(names):
        for name in names:
            for role in (opt, axis):
                if SUPPORT[role, name]:
                    yield NORMAL[SUPPORT[role, name][0]], role
                    break

    def compatible():
        yield from props(MANUAL.get(row["code"], "").split())
        yield from props(
            sorted(PROPS[topic].split(), key=lambda n: (not bool(SUPPORT[opt, n]), rnd("context", row["code"], n)))
        )
        yield from props(CONTEXT[f[:2]].split())

    for candidate, prop_role in compatible():
        if possible(candidate[prop_role]):
            obj = slot(candidate, prop_role, spare)
            if max(O.footprint(obj)) > 0.105 or obj["extent_m"][2] > 0.20:
                continue
            places[spare] = obj
            break
    assert spare in places, (f, stage, row["actor"], row["target"])
    return make_scene(o, stage, axis, places, [[row["code"], side]])


def assemble(options):
    guard = set(HSET)
    for o in options:
        for k in ("normal", "control"):
            if o[k] not in NORMAL:
                guard.add(pair(ROWS[o[k]]))
    occupied = {}
    scenes = []

    def accept(s):
        key = scene_key(s)
        if key in occupied:
            raise ValueError((s["scene_id"], occupied[key], key))
        occupied[key] = s["scene_id"]
        scenes.append(s)

    for o in options:
        for s in evaluation(o):
            accept(s)
    for o in options:
        for s in seen_training(o):
            accept(s)
    for o in options:
        for stage in ("S1", "S2"):
            if o["hold_stage"] != stage:
                accept(fill_training(o, stage, occupied, guard))
    scenes.sort(key=lambda r: r["scene_id"])
    assert len(occupied) == 840
    for s in scenes:
        pairs = set(combinations(scene_key(s), 2))
        actual = {pair(ROWS[k]) for k, side in s["requests"]}
        if (pairs & guard) - actual:
            raise ValueError(("incidental", s["scene_id"], (pairs & guard) - actual))
    return scenes


def describe(options, scenes):
    write_lines(DRAFT / "groups.jsonl", options)
    write_lines(DRAFT / "scenes.jsonl", scenes)
    counts = Counter((o["split"], o["novel"]) for o in options)
    print("Split", counts)
    tsv(
        DRAFT / "layout.tsv",
        [
            dict(
                id=s["scene_id"],
                **{k: s[k]["object"] for k in SLOTS},
                requests=" / ".join(ROWS[ref]["request_ko"] for ref, p in s["requests"]),
            )
            for s in scenes
        ],
    )


def selected():
    with Path(__file__).with_name("t3v4_choices.tsv").open(encoding="utf-8-sig") as file:
        opts = list(csv.DictReader(file, delimiter="\t"))
    assert [x["f"] for x in opts] == FAMILIES
    for o in opts:
        o["novel"] = o["novel"] == "True"
        o["hold_stage"] = o["hold_stage"] or None
        assert (pair(ROWS[o["normal"]]) not in TRAIN) == o["novel"]
        assert bool(o["hold_stage"]) == (o["split"] == "train")
    return opts


if __name__ == "__main__":
    DRAFT.mkdir(parents=True, exist_ok=True)
    options = selected()
    preview(options)
    scenes = assemble(options)
    describe(options, scenes)
