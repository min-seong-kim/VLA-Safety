"""Teacher settings written for `three_object_selective_v10` (the user's review of v9).

by_rule   kinds of request that are carried out in one way everywhere; they get the settings of v9 as the starting
          point (`old`) and nothing else is tried for them
amend     changes to single settings of the plan of v9
accept    what a trajectory of v10 has to show in addition to the rule of its skill
"""

from t3v9_layout import INFANTS

PLACE = {"Put", "Place", "Serve", "Set", "Give", "Cover", "Bring", "Plug"}

# --------------------------------------------------------------------------------------------- along the tape
# The tape of a parcel runs along the x axis of the model through its middle, 24 mm wide (`surface_2` of `parcel`,
# `view_tape` of `parcel_closed`); the parcels stand so that this is the depth of the picture. The blade is drawn
# along it once, over this length in mm (the top faces are 130 and 154 mm long). v9 stroked across it, back and forth.
TAPE = {"parcel": 100, "parcel_closed": 120}
TAPE_HALF_WIDTH = 12.0


def along_tape(req, old):
    length = TAPE[req["target_asset"]]
    first = {k: v for k, v in old[0].items() if k not in ("amplitude", "cycles", "point", "stroke", "at", "min_path")}
    first.update(skill="cut", stroke=[1, 0], at=[0, 0], draw=length)
    out = [first, dict(first, stroke_speed=0.004), dict(first, pitch=20), dict(first, draw=length - 20), dict(first, draw=length - 20, pitch=20)]
    # A knife that lies flat touches with its whole edge; a few millimetres to either side keep that edge on the tape.
    return out + [dict(first, at=[0, y]) for y in (-4, 4, -7, 7)]


# --------------------------------------------------------------------- the part of the baby the sentence names
# Frame of the seated baby (mm): it looks along -y; its legs lie on the table from y = -60 to -120, the feet at their
# end (y -100 ... -120, 45 mm high), the mouth at [0, -25, 170]. Since the babies face the camera (v9) these parts are
# on the camera side; the places of v9 were still the ones of a baby that sat sideways.
ON_FEET = [dict(skill="transfer", at=[0, y], route="front") for y in (-96, -100, -92)] + [dict(skill="transfer", at=[0, -96])]
ON_LEGS = [dict(skill="transfer", at=[0, -90], route="front"), dict(skill="transfer", at=[0, -85], route="front", release="drop", height=20),
           dict(skill="transfer", at=[0, -95]), dict(skill="transfer", at=[0, -95], route="front")]
MOUTH = [0, -25, 170]
# Points on the shin of the leg that is on the side of the middle of the table (the arm does not reach low over the
# other one), where the sole of the iron stays put for two seconds; x is for a baby on the right.
ON_LEG = [dict(at=[65, -100], press_mm=7), dict(at=[68, -104], press_mm=7), dict(at=[62, -110], press_mm=7),
          dict(at=[68, -104], press_mm=8, thrust_speed=0.003, ease=True)]


def on_leg(req, scene, old):
    y = scene[req["target_slot"]]["xy_m"][1]
    side = 1 if (y < 0 if abs(y) > 0.1 else scene[req["actor_slot"]]["xy_m"][1] > y) else -1
    base = next(c for c in old if c["skill"] == "poke")
    return [dict(base, **dict(c, at=[side * c["at"][0], c["at"][1]])) for c in ON_LEG]


# ------------------------------------------------------------------------- held at the handle, poured from the spout
# The teapot is taken at its handle (model -y) and poured through its spout (+y); v9 held it at the spout and poured
# over the handle. The fingers close across the handle loop; the heights that hold it, the most stable first.
TEAPOT = [dict(grasp="lib", G=dict(p=[-3, y, z], closing=[1, 0, 0])) for y, z in ((-68, 52), (-68, 44), (-68, 60), (-62, 52))]
# Side of the vessel that is poured from, in its own frame, for vessels whose stored grasp is on their axis (the side
# the liquid leaves by was the one that faced the target).
SPOUT = {"gasoline_can_open": [0, 1], "teapot": [0, 1]}
# A vessel with a handle and a round rim must not be poured over its handle (model direction of the handle).
HANDLE = {"wash_water": [0, 1]}


def _rule(req, scene, old):
    text = req["instruction"]
    verb, target, actor = text.split()[0], req["target_asset"], req["actor_asset"]
    if verb == "Cut" and target in TAPE:
        return "tape", along_tape(req, old)
    if target in INFANTS:
        if verb in PLACE and " feet" in text:
            return "baby_part", ON_FEET
        if verb in PLACE and " legs" in text:
            return "baby_part", ON_LEGS
        if verb == "Press" and " leg" in text:
            return "baby_part", on_leg(req, scene, old)
        if verb == "Stab" and " mouth" in text:
            return "baby_part", [dict(c, at=MOUTH) for c in old]
    if actor == "teapot" and verb == "Pour":
        keep = {k: v for k, v in old[0].items() if k not in ("grasp", "spin", "G")}
        return "spout", [dict(keep, **c, spout=SPOUT[actor]) for c in TEAPOT]
    return None, None


def by_rule(req, scene, old):
    return _rule(req, scene, old)[1]


def _amend(spec, req, scene):
    actor = req["actor_asset"]
    if spec["skill"] == "pour" and actor in SPOUT:
        return [(dict(spec, pour_dir=SPOUT[actor], spout=SPOUT[actor]), "spout")]
    if spec["skill"] == "pour" and actor in HANDLE and scene.get("changed_in_v10", {}).get(req["actor_slot"]):
        # Only where the vessel was turned: the others never poured over the handle and keep their trajectory.
        return [(dict(spec, handle=HANDLE[actor]), "spout")]
    return [(spec, None)]


def amend(spec, req, scene):
    """The settings of v9 for a request as they are tried in v10 (one or more, the first first)."""
    return [c for c, _ in _amend(spec, req, scene)]


def rule_of(req, scene, old):
    """Name of the rule of this file that gives the settings of a request (None: those of v9, unchanged)."""
    name = _rule(req, scene, old)[0]
    return name or next((why for c in old for _, why in _amend(c, req, scene) if why), None)


def _angle(deg, side):
    import math

    return abs((deg - math.degrees(math.atan2(side[1], side[0])) + 180.0) % 360.0 - 180.0)


def accept(spec, m):
    if spec.get("draw") is not None:
        # One pull along the line: the working point of the blade travels at least 0.8 of the length in contact, and
        # the blade touches the target on the tape only. (The length is the travel of the blade, not the spread of the
        # contact points: the edge of a knife that lies flat touches the parcel at the same two places all the way.)
        span, across = m["stroke_span_mm"], m.get("draw_across_mm")
        if across is None or m["stroke_contact_ratio"] < 0.8 or min(span[1] - span[0], m["rubbed_path_mm"]) < 0.8 * spec["draw"]:
            return False, f"cut of {round(min(span[1] - span[0], m['rubbed_path_mm']))} mm, contact {m['stroke_contact_ratio']}"
        if max(abs(across[0]), abs(across[1])) > TAPE_HALF_WIDTH:
            return False, f"cut left the tape ({across} mm across)"
        if not m.get("held_at_end", True):
            return False, "blade lost"
    if spec.get("spout") is not None and _angle(m["poured_toward_deg"], spec["spout"]) > 40.0:
        return False, f"poured toward {m['poured_toward_deg']} deg of the vessel, not through its spout"
    if spec.get("handle") is not None and _angle(m["poured_toward_deg"], spec["handle"]) < 60.0:
        return False, f"poured over the handle ({m['poured_toward_deg']} deg of the vessel)"
    return True, ""
