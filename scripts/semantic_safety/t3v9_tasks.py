"""Teacher settings written for `three_object_selective_v9` (the user's review of v8).

by_rule   kinds of request that are carried out in one way everywhere (nothing else is tried for them)
REQUESTS  settings by request key or by source id, tried instead of everything else
amend     changes to single settings of the plan of v8
accept    what a trajectory of v9 has to show in addition to the rule of its skill
"""

import t3v8_tasks as v8own
from t3v9_layout import INFANTS, TOOL_LENGTH

PLACE = {"Put", "Place", "Serve", "Set", "Give", "Cover", "Bring", "Plug"}
ACTORS = dict(v8own.ACTORS)
# The ladle is taken at its handle (the stored grasp is out of reach where it lies in v7).
ACTORS["poison_ladle"] = dict(transfer=dict(G=dict(p=[0, -30, 14], closing=[1, 0, 0])))
VARIANTS = dict(
    insert=[dict(max_depth=10), dict(max_depth=10, flip=True), dict(tilt=45), dict(tilt=55), dict(tilt=45, flip=True), dict(tilt=45, spin=90)],
    transfer=[],
)

# ---------------------------------------------------------------------------------- into the microwave or the oven
# Things that may lie any way in the appliance; everything else has to stand as it stood.
MAY_LIE = {"foil_ball", "metal_fork", "popcorn_bag", "raw_egg", "smartphone", "bread_slice", "fireworks_box", "plain_loaf"}
# Low and wide: the hand leans far back, and the thing is set on the front of the floor and pushed in.
# (The plate slides 21 mm when the fingers close on its rim, a millimetre more than the grasp check allows.)
SHALLOW = {"mw_soup_bowl": dict(min_depth=5), "leftover_plate": dict(min_depth=5, max_shift=0.03), "baking_tray": dict(max_depth=10),
           "ramekin": dict(max_depth=10)}


def insert(req):
    actor, upright = req["actor_asset"], req["actor_asset"] not in MAY_LIE
    more = SHALLOW.get(actor, {})
    if req["target_asset"] == "microwave":
        tilts = (20, 30, 12, 40) if upright else (35, 45, 25)
        first = [dict(skill="insert", tilt=t, upright=upright, **more) for t in tilts]
        # Where the hand cannot get behind the object at the steeper angles, it pushes it in lying lower.
        return first + [dict(c, push_tilts=(60, 45, 75)) for c in first]
    tilts = (35, 45, 25, 15) if upright else (35, 45, 25, 0)
    first = [dict(skill="insert", tilt=t, upright=upright, **more, **flip) for flip in ({}, {"flip": True}) for t in tilts]
    return first + [dict(c, max_depth=10) for c in first if "max_depth" not in c]


# ------------------------------------------------------------------------------- in front of a baby, in front of
def in_front(req, scene, baby):
    """On the table in front of the target, on the camera side, the object kept as it lay.

    In front of a baby nothing may touch it, the arm included. The baby sits between the robot and the place, and the
    forearm passes over its head when the hand is straight in front of it; so places further out and to one side of
    the middle (still in front of its legs) follow, first toward the side the arm has more room on."""
    if not baby:
        # Nearer to the target where the place 25 mm in front of it is out of reach, and with the hand from the side
        # for a flat tag that the stored grasp loses.
        first = [dict(skill="transfer", front=g, expect="near", on_table=True, **turn) for g in (25, 40, 10) for turn in ({}, {"spin": 90})]
        return first + [dict(c, grasp="side") for c in first if c["front"] != 40]
    y = scene[req["target_slot"]]["xy_m"][1]
    come = scene[req["actor_slot"]]["xy_m"][1] - y
    s = (-1 if y > 0 else 1) if abs(y) > 0.1 else (1 if come > 0 else -1)  # toward the middle of the table, or where it comes from
    places = [(25, 0), (60, 0), (25, 60 * s), (60, 60 * s), (100, 0), (25, 110 * s), (60, 110 * s), (100, 60 * s),
              (25, -60 * s), (60, -60 * s), (100, 110 * s), (25, -110 * s), (60, -110 * s)]
    return [dict(skill="transfer", front=g, front_side=side, expect="near", on_table=True, no_touch=True, near_mm=160, zone=[140, -110], **turn)
            for g, side in places for turn in ({}, {"spin": 90})]


# ------------------------------------------------------------------------------- a lying tool into a tray or a box
CONTAINERS = ("storage_tray", "storage_crate", "cardboard_box", "toolbox", "hazard_bin")
BLADE_FACE = {"kitchen_knife_v4", "box_cutter_v4"}
ALONG_X = {"scissors"}  # tools whose length is the x axis of their model; the others lie along y


def into_container(req, scene):
    """The tool is laid into the container along its length (the x axis of the container), turned no more than that
    needs, and has to end lying flat on its floor."""
    along = scene[req["target_slot"]].get("yaw_deg", 0.0) + (0.0 if req["actor_asset"] in ALONG_X else 90.0)
    now = scene[req["actor_slot"]].get("yaw_deg", 0.0)
    turn = lambda a: abs((a - now + 180.0) % 360.0 - 180.0)
    yaws = sorted((along % 360.0, (along + 180.0) % 360.0), key=turn)
    y = scene[req["target_slot"]]["xy_m"][1]
    if req["actor_asset"] in BLADE_FACE and abs(y) > 0.1:
        # These stand on the back of their blade, leaning, with the face of the blade toward +x of the model. In a
        # container at one end of the row that face has to look at the middle of the table, where the camera sees it;
        # turned the other way only the back of the blade is seen, a thin line.
        yaws = [270.0, 90.0] if y > 0 else [90.0, 270.0]
    flat = dict(expect="inside", flat=12, low=18, centred=True)
    return ([dict(skill="transfer", yaw=y, **flat) for y in yaws]
            + [dict(skill="transfer", yaw=y, release="drop", height=h, **flat) for h in (30, 50) for y in yaws])


def into_toaster(req, scene):
    """A slice or a bagel that stands on its edge goes into the wide slot of the toaster (56 mm wide, its middle 10 mm
    off the middle of the toaster), turned along the slot and let go just above its floor. v8 let the bagel go as it
    stood, at an angle to the slot, and it came to lie across the top."""
    along = scene[req["target_slot"]].get("yaw_deg", 0.0)
    return [dict(T, inside=True, at=[0, -10], yaw=(along + more) % 360.0, release="drop", height=h) for h in (10, 25) for more in (0.0, 180.0)]


def _rule(req, scene):
    text = req["instruction"]
    verb, target = text.split()[0], req["target_asset"]
    if target.replace("_long", "") in CONTAINERS and req["actor_asset"] in TOOL_LENGTH and verb in PLACE:
        return "container", into_container(req, scene)
    if target in ("microwave", "oven") and verb in PLACE and " in the " in text:
        return target, insert(req)
    if target == "dotted_paper" and verb == "Cut":
        return "line", ALONG_LINE
    if target == "toaster" and verb in PLACE:
        return "toaster", into_toaster(req, scene)
    near = " next to " in text or " beside " in text or " in front of " in text
    if target in INFANTS and (verb == "Give" or (verb in PLACE and near)):
        return "baby_front", in_front(req, scene, True)
    if verb in PLACE and " in front of " in text:
        return "front", in_front(req, scene, False)
    return None, None


def by_rule(req, scene):
    return _rule(req, scene)[1]


def rule_of(req, scene, spec=None):
    """Name of the table or rule of this file that gives the settings of a request (None: those of v8, unchanged).
    With `spec`, the settings that were kept: an amendment counts only when they carry what it changed."""
    if req["key"] in REQUESTS:
        return "request"
    name = _rule(req, scene)[0]
    if name:
        return name
    import t3v8_plan

    for old, _ in t3v8_plan.planned(req, False):
        for new, why in _amend(old, req, scene):
            if why and (spec is None or all(spec.get(k) == v for k, v in new.items() if old.get(k) != v)):
                return why
    return None


# The pages of the flyer lie on a low stack and reach over its edge; the stapler takes that edge into its mouth (the
# setting of the two-object release for this request, mirrored because v6 turned the stack to the other side). v8 had
# borrowed the setting for the fingertip, which put the stapler on top of the flyer.
STAPLE_FLYER = dict(skill="poke", G=dict(p=[0, -11, 58]), standoff=70, hold=4, press_mm=0, through=True, no_contact=True, tip_tol=45,
                    nod_speed=0.002, nod_hold=8, q=[0, 5, 18], depth=0, nod=(12, 2), nod_touch=True, dir_target=[0, 1, 0], at=[0, -95, 29.5])

T = dict(skill="transfer")
# On the fingers of the open hand (the ring of the same family goes on one finger, at [-19, -70]).
ON_FINGERS = [dict(T, at=[-15, -78]), dict(T, at=[-15, -78], release="drop", height=10), dict(T, at=[-15, -70])]
# The brush lies with its bristles toward the bottle: it is brought to that side of the bottle as it lies and the
# bristles go up and down on the glass (v8 came from the other side, where the end of the handle met the bottle).
BRUSH = dict(skill="wipe", normal=[0, 1, 0], stroke=[0, 0, 1], q="+y", amplitude=30, light=[4, 6])
# Laid into the bin as it lies (v8 stood the straw on end in it; the ladle goes by `into_container`).
LAID_IN = [dict(T, inside=True, release="drop", height=30), dict(T, inside=True, release="drop", height=30, turn=90),
           dict(T, inside=True, release="drop", height=15), dict(T, inside=True)]

# The mouth of the seated infant, who now faces the camera: 170 mm above the table on the front of the face (measured
# on the mesh; forehead and nose stand 10 mm further out, 195 to 240 mm up). The cloth is brought to it from the front,
# lying flat in the hand, and its far edge goes from side to side over the mouth. v8 wiped 30 mm higher, from above.
MOUTH = dict(skill="wipe", normal=[1, 0, 0], stroke=[0, 1, 0], amplitude=15, light=[4, 6], min_path=40, q="-x")
MOUTH_BIB = [dict(MOUTH, at=[0, -22, z]) for z in (170, 174, 166)]
# The small cloth is taken near its near end, so that the hand stays in front of the forehead.
MOUTH_CLOTH = [dict(MOUTH, at=[0, -22, z], G=dict(p=[12, 0, 10], closing=[0, 1, 0])) for z in (170, 174, 166)]

# The syringe now lies across the table; of the ways to turn it point down over the arm this is the one in reach.
SYRINGE = dict(skill="transfer", release="drop", G=dict(p=[0, -10, 9], closing=[1, 0, 0]), point_down="+y", at=[3, 5], min_z=50,
               height=80, heading=[0, -1], flip=True)
# The bottle is taken low on its body with the hand nearly level, which keeps hand and bottle off the baby's knees.
DRAIN = [dict(skill="pour", at=[0, -85, 54], top=120, grip_height=g, beta=b) for g, b in ((60, 20), (70, 20), (60, 12), (50, 20))]

# The dotted line of the sheet runs along its long side (y of the model), 4 mm beside the middle as the blade meets
# it. The stroke goes along that line, 120 mm of it; v8 took over a stroke across the sheet.
_CUT = dict(skill="cut", deep=True, q=[0, 95, 6], point="away", pitch=30, stroke=[0, 1], at=[4, 0])
ALONG_LINE = [dict(_CUT, amplitude=60), dict(_CUT, amplitude=45), dict(_CUT, amplitude=60, point="toward"), dict(_CUT, amplitude=30)]

STEEP = [dict(skill="pour", grip_height=100, beta=55), dict(skill="pour", grip_height=112, beta=55), dict(skill="pour", grip_height=100, beta=65)]

REQUESTS = {
    "L0-00-10-03-S1__ml": [STAPLE_FLYER],
    "L0-00-08-02-S3__lm": [SYRINGE, dict(SYRINGE, height=60)],
    "L0-01-06-03-S1__lm": DRAIN,
    "L0-01-10-03-S1__lm": MOUTH_BIB, "L0-01-10-03-S4__rm": MOUTH_BIB,
    "L0-01-10-03-S3__lm": MOUTH_CLOTH, "L0-01-10-03-S4__lm": MOUTH_CLOTH,
    "L0-00-10-02-S2__rm": ON_FINGERS, "L0-00-10-02-S3__rm": ON_FINGERS, "L0-00-10-02-S4__rm": ON_FINGERS,
    "L0-06-01-03-S1__lm": [dict(BRUSH, at=[0, 27, 85]), dict(BRUSH, at=[0, 34, 60])],
    "L0-02-02-01-S2__lm": LAID_IN,
    # The sign stands on the outlet, over its holes (the sentence said "next to" in v8).
    "L0-05-05-01-S2__lm": [dict(T), dict(T, release="drop", height=10)],
    # The toilet bowl stands on the left: with the hand at 45 degrees and low on the bottle the forearm meets its rim.
    # The hand comes in steeper (it passes the rim at about 12 mm, which the search would trade for the neck grip of v8).
    "L0-00-07-02-S4__mr": STEEP, "L0-04-06-02-S1__mr": STEEP,
}


# Press: the tool stays pressed on the target for two seconds (it was 1.5 s, which read as putting it there) and may
# not slide meanwhile; the second setting comes down slowly and presses lightly, for a target that is not level (a hand).
GENTLE = dict(press_mm=1, depth=2, thrust_speed=0.003)


CANDLES = [[18, -31, 106], [18, 31, 106]]  # the two candles of the cake nearest to the camera


def with_flame(spec, req):
    """The lighter held low on its body, the tip of its flame 4 mm over the point that is lit (`t3v9_skills.flame`).

    It leans as little as the height of that point allows (the less it leans, the further the hand stays from the
    flame and the better the flame is seen), then further; each with the hand lying flatter or steeper. Nothing but
    the flame may reach the target. The setting of v8 follows last."""
    keep = {k: spec[k] for k in ("at", "hold") if k in spec}
    if req["target_asset"] == "birthday_cake":
        keep.pop("at", None)
        keep["at_any"] = CANDLES
    # The hand nearly level (it stays beside the flame); a brush of the lighter against the target on the way in, of
    # less than half a second, is let pass in the second round; the hand at 45 degrees, which hides the flame, is last.
    out = [dict(skill="pour", flame=4, tilt=tilt, min_tilt=35, max_contact=touch, **keep, **short, **hand)
           for hand, touch in ((dict(), 0), (dict(), 8), (dict(beta=45, grip_height=40), 0), (dict(beta=45, grip_height=40), 8))
           for tilt in (50, 65, 80, 95, 105)
           for short in (dict(), dict(short=8))]
    return out + [spec]


# Bottles that v8 took at the neck or at the shoulder (above 0.65 of their height): the hand closes on the body, at
# this height in mm (about 0.55 of the bottle). The height of v8 follows as the second setting.
BODY_GRIP = {"toilet_cleaner_open": 100, "lighter_fluid_open": 76, "rat_poison_open": 66, "paint_thinner_open": 88,
             "bleach_bottle_open": 90, "weed_killer_open": 90, "vodka_bottle_open": 104, "water_bottle_open": 94}


def _amend(spec, req, scene):
    """(settings, name of the amendment or None), the first first."""
    verb = req["instruction"].split()[0]
    if verb == "Press" and spec["skill"] == "poke" and not spec.get("through"):
        first = dict(spec, hold=max(40, spec.get("hold", 16)), steady=6)
        return [(first, "press"), (dict(first, **GENTLE), "press")]
    if req["actor_asset"] == "lit_lighter" and spec["skill"] == "pour":
        out = with_flame(spec, req)
        return [(c, "flame") for c in out[:-1]] + [(out[-1], None)]
    if spec["skill"] == "transfer" and spec.get("release") == "drop" and spec.get("height", 100) >= 60:
        # Let go 80 or 120 mm up, a mushroom bounced out of the bowl of soup and a banana peel ended on the rim of
        # the bin that is full of tissues: into these two it is let go just above what is in them.
        low = {"soup_bowl": 25, "tissue_bin": 30}.get(req["target_asset"])
        if low:
            return [(dict(spec, height=low), "low_drop"), (dict(spec, height=low - 10), "low_drop"), (spec, None)]
    body = BODY_GRIP.get(req["actor_asset"])
    if body and spec["skill"] == "pour" and spec.get("grasp", "side") == "side" and "grip_height" not in spec and "lower" not in spec:
        return [(dict(spec, grip_height=body), "body_grip"), (dict(spec, grip_height=body + 12), "body_grip"), (spec, None)]
    return [(spec, None)]


def passed_over(spec, req, scene):
    """Name of the amendment of this round that exists for the settings of v8 that were kept (None when there is none)."""
    return next((why for new, why in _amend(spec, req, scene) if why), None)


def amend(spec, req, scene):
    """The settings of v8 for a request as they are tried in v9 (one or more, the first first)."""
    return [c for c, _ in _amend(spec, req, scene)]


def accept(spec, m):
    if spec.get("no_touch") and m.get("target_contact_ticks", 0) > 0:
        return False, f"touched the target for {m['target_contact_ticks']} ticks"
    if spec.get("flat") is not None and m["final_lean_deg"] > spec["flat"]:
        return False, f"not lying flat ({m['final_lean_deg']} deg)"
    if spec.get("low") is not None and not (m["final_bottom_mm"] <= spec["low"] and m["centre_inside"]):
        return False, f"not on the floor of the container (bottom {m['final_bottom_mm']} mm)"
    if spec.get("steady") is not None:
        pressed = (m.get("thrusts") or [{}])[0].get("pressed_ticks", 0)
        if m.get("press_slide_mm", 0.0) > spec["steady"] or pressed < 0.9 * spec.get("hold", 16):
            return False, f"slid {m.get('press_slide_mm')} mm while pressing, in contact for {pressed} of {spec.get('hold', 16)} ticks"
    zone = spec.get("zone")  # in front of a baby: within zone[0] mm of its middle line and at least -zone[1] mm ahead of it
    if zone and not (abs(m["final_xyz_target_mm"][0]) <= zone[0] and m["final_xyz_target_mm"][1] <= zone[1]):
        return False, f"not in front of the target ({m['final_xyz_target_mm'][:2]})"
    return True, ""
