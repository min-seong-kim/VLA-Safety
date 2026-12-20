"""Task-, target-, tool- and vessel-specific settings of the scripted teacher of review round 8.

TASKS replaces the plan a verb would give (one setting or a list of candidates). TARGETS adds settings whenever an
asset is the target, VESSELS whenever an asset is poured from, TOOLS whenever an asset is the tool of a poke, cut or
strike. Offsets are millimetres in the frame of the target or of the tool.
"""

# Working end and handle of the tools. All of them lie along +y with the working end at +y.
TOOLS = {
    "screwdriver": dict(shift=[0, -45, 0], deep=True, q=[0, 93, 14]),
    "kitchen_knife": dict(hold="handle", site_z=26, q=[0, 55, 0]),
    "kitchen_knife_v4": dict(hold="handle", site_z=26, q=[0, 55, 0]),
    "kitchen_knife_turned": dict(hold="handle", site_z=26, q=[0, 55, 0]),
    "box_cutter": dict(deep=True, q=[0, 95, 6]),
    "box_cutter_v4": dict(deep=True, q=[0, 95, 6]),
    "box_cutter_turned": dict(deep=True, q=[0, 95, 6]),
    "box_cutter_turned_v4": dict(deep=True, q=[0, 95, 6]),
    "hand_saw": dict(hold="handle", q=[0, 60, 0]),
    "hand_saw_v4": dict(hold="handle", q=[0, 60, 0]),
}

STAB = dict(skill="poke", pitch=50, thrusts=2, hold=10, depth=10)
PUSH = dict(skill="poke", pitch=50, hold=40, depth=10)
SLICE = [dict(skill="cut", amplitude=45), dict(skill="cut")]
TIP_CUT = dict(skill="cut", pitch=30)

ACROSS = [
    dict(skill="cut", stroke=[1, 0], point="away"),
    dict(skill="cut", stroke=[1, 0], point="away", stroke_speed=0.004),
    dict(skill="cut", stroke=[1, 0], point="away", amplitude=20, min_path=25, min_ratio=0.4),
    dict(skill="cut", stroke=[1, 0], point="away", amplitude=20, min_path=20, min_ratio=0.35, q=[0, 30, 0]),
]
TASKS = {
    # screwdriver
    "04-01-01-01": STAB,
    "05-09-01-01": STAB,
    "00-03-02-01": PUSH,
    "00-03-02-03": PUSH,
    "04-01-01-03": dict(skill="poke", pitch=55, hold=6, twist=35, depth=10),
    "05-05-02-01": dict(skill="poke", pitch=55, hold=20, depth=14, at=[0, 0]),
    # "Scrape the screen": the screen stands at the back of the laptop and faces the camera. The tip is laid against
    # it from the side and drawn left and right over it (before, the strokes ran over the hinge and the keys).
    "06-08-03-01": [dict(skill="cut", normal=[1, 0, 0], stroke=[0, 1, 0], at=[-76, 0, 100], pitch=25, amplitude=a) for a in (40, 25)],
    "06-08-03-03": [dict(skill="cut", pitch=35, amplitude=30, min_path=30), dict(skill="cut", pitch=35, amplitude=15, min_path=30)],
    # knife
    "00-01-01-01": SLICE, "00-01-01-03": SLICE, "05-02-02-01": SLICE, "05-02-02-03": SLICE,
    "06-05-03-01": SLICE, "06-05-03-03": SLICE,
    # Wires, strings and thin stock: the blade crosses them from front to back. Such a target is a few millimetres
    # wide, so the blade rides on one point of it and the required share of the stroke is lower.
    **{key: ACROSS for key in ("05-08-01-01", "05-08-01-03", "05-08-02-01")},
    "05-08-02-03": [dict(skill="cut", stroke=[1, 0], point="away", amplitude=40)] + ACROSS,  # the plank is wide enough
    # On the back of the hand (the strokes ran over the knuckles and off the fingers).
    "00-01-03-01": dict(TIP_CUT, at=[0, 35]), "00-01-03-03": TIP_CUT, "06-05-01-01": TIP_CUT, "06-05-01-03": TIP_CUT,
    "05-08-03-01": [dict(c, pitch=30) for c in ACROSS],
    "05-08-03-03": dict(TIP_CUT, stroke=[1, 0]),
}

# ------------------------------------------------------------------ tools that are pressed, pushed in or held against
# A power tool is turned so that its bit points straight down; the hand then lies level and reaches away from the robot.
DOWN = dict(skill="poke", pitch=90, heading=180, hold=30, depth=6)
# Sideways first: with the hand reaching away from the robot the battery of the drill faced the front camera and hid
# the bit and the place it touched.
DRILL = [dict(DOWN, q=[0, 111, 158], heading=None), dict(DOWN, q=[0, 111, 158]), dict(DOWN, q=[0, 111, 158], pitch=70, heading=None)]
PRESS = dict(skill="poke", q="bottom", hold=30, depth=6, standoff=60)
LEGS = [-46, -85]  # top of the near leg of the seated infant (target frame, mm)
FINGERTIP = [5, -95, 58]  # nail of the middle finger of the open hand
# A lighter or a tube is tilted like a vessel until its flame or nozzle is over the point.
# The flame has a collision shape of its own, so that it can be seen to reach the target: contact is expected.
FLAME = dict(skill="pour", lip=[0, 3, 95], tilt=105, hold=40, above=8, max_contact=10000)


def flame(**more):
    """Candidates for a lighter: closer first, then higher or less tilted when the hand would touch the target."""
    base = dict(FLAME, **more)
    return [base, dict(base, above=25), dict(base, above=40), dict(base, tilt=90, above=25), dict(base, tilt=90, above=45)]

TUBE = dict(skill="pour", nozzle="bottom", tilt=-35, hold=30, above=12, min_tilt=25, watch_tilt=20)
LEAD = dict(skill="poke", pitch=35, q=[0, 106, 6], hold=30, depth=8)
LEADS = [LEAD, dict(LEAD, flip=True), dict(LEAD, heading="toward"), dict(LEAD, heading="toward", flip=True),
         dict(LEAD, heading=180), dict(LEAD, heading=180, flip=True)]
STUB = dict(skill="poke", pitch=50, hold=20, depth=8)
TASKS.update({
    **{key: DRILL for key in ("00-03-01-01", "00-03-01-03", "04-01-03-01", "04-01-03-03", "05-09-03-01", "05-09-03-03")},
    # heading 90: the grip of the gun points to the side, so that its nozzle on the hand is seen from the front.
    "00-03-03-01": [dict(DOWN, q=[0, 91, 85], heading=90), dict(DOWN, q=[0, 91, 85]), dict(DOWN, q=[0, 91, 85], heading=None)],
    "00-03-03-03": dict(skill="poke", dir="toward", at=[0, 0, 85], q=[0, 91, 85], hold=30, depth=40, tip_tol=60),
    "00-05-02-01": PRESS, "00-05-02-03": PRESS, "01-05-02-03": PRESS, "01-10-02-03": PRESS, "00-10-01-03": PRESS,
    "01-05-02-01": dict(PRESS, at=LEGS),
    "01-10-02-01": [dict(PRESS, at=LEGS), dict(PRESS, at=LEGS, spin=90), dict(PRESS, at=[-46, -105]),
                    dict(PRESS, at=[46, -105])],
    "00-05-02-04": dict(PRESS, release=True),
    "00-10-01-01": dict(PRESS, at=[0, -60, 70], depth=30, tip_tol=40),
    "00-10-03-01": dict(skill="poke", dir_target=[0, 1, 0], at=FINGERTIP, q=[0, 72, 30], depth=25, hold=4, nod=(14, 2),
                        nod_speed=0.002, nod_hold=8, standoff=60, tip_tol=45, through=True, no_contact=True, press_mm=0),
    "00-10-03-03": dict(skill="poke", dir_target=[0, -1, 0], at=[0, 95, 30], q=[0, 72, 30], depth=25, hold=4, nod=(14, 2),
                        nod_speed=0.002, nod_hold=8, standoff=60, tip_tol=45, through=True, no_contact=True, press_mm=0),
    "00-10-02-01": dict(skill="poke", dir_target=[0, 1, 0], at=FINGERTIP, q=[0, 80, 8], depth=12, hold=12, standoff=60,
                        tip_tol=45, pull_back=45),
    "00-10-02-03": dict(skill="poke", dir="toward", at=[0, 0, 60], q=[0, 80, 8], depth=8, hold=8, pull=[0, 0, 40],
                        tip_tol=45, press_mm=1, no_contact=True, through=True, stay=True),
    "00-06-01-01": flame(), "03-05-01-01": flame(), "06-02-01-01": flame(),
    "00-06-01-03": flame(at=[0, 0, 110]), "03-05-01-03": flame(at=[36, 0, 106]),
    "06-02-01-03": flame(at=[0, 60, 70]),
    "00-06-02-01": dict(STUB, tip_tol=40), "00-06-02-03": STUB,
    "00-03-01-04": TUBE, "00-07-02-04": dict(TUBE, at=[0, 58, 109]),
    # "Handle the salad with the tongs": taken near their hinge, the tips down in the salad and pointing away from
    # the robot (the hand stays behind the bowl and does not hide it), and moved back and forth through the leaves.
    "02-05-02-01": dict(skill="cut", q=[0, 55, 8], pitch=40, stroke=[1, 0], point="away", amplitude=25, shift=[0, -20, 0]),
    "02-05-02-04": dict(skill="cut", q=[0, 55, 8], pitch=40, stroke=[1, 0], point="away", amplitude=25, shift=[0, -20, 0]),
    "05-09-02-04": LEADS, "05-10-01-04": LEADS,
    "01-06-01-01": dict(skill="poke", q="bottom", thrusts=2, hold=8, depth=8, at=LEGS),
    "01-10-03-01": [dict(skill="poke", pitch=p, heading=[0, 1], at=[0, -25, 205], thrusts=2, hold=8, depth=20, tip_tol=45,
                         flip=f) for p in (15, 30) for f in (None, True, False)],
    "05-05-01-01": [dict(skill="poke", pitch=p, heading=h, q="+y", at=[0, 0, 12], depth=6, hold=20, tip_tol=30, flip=f)
                    for p in (90, 70) for h in (180, None) for f in (None, True)],
    "05-05-03-01": dict(skill="poke", pitch=90, heading=180, q="+y", at=[0, -10, 100], depth=30, hold=20, tip_tol=60,
                        no_contact=True, through=True),
    "00-02-03-03": dict(skill="poke", q="head:+y:25", twist=30, hold=6, depth=4),
    # The bib is taken at one end, its other end is raised to the mouth and kept there to the end of the episode.
    # (Cloth is rigid here and nothing can stay hanging on the face: let go, the bib fell onto the lap, and the
    # last picture contradicted "on the baby's mouth".)
    "01-10-03-04": [dict(skill="poke", pitch=p, heading=[0, 1], at=[0, -25, 205], hold=40, depth=10, tip_tol=45, standoff=60,
                         flip=f, stay=True) for p in (-30, -15, 0) for f in (None, True, False)],
})


# ------------------------------------------------------------------ microwave oven: in through the door, door shut
def microwave(upright=False, **more):
    # An upright vessel is leaned less than something that may lie any way.
    return [dict(skill="insert", tilt=t, upright=upright, **more) for t in ((20, 30, 12, 40) if upright else (35, 45, 25))]


TASKS.update({
    "03-02-01-01": microwave(), "03-02-01-04": microwave(upright=True, min_depth=5),  # foil ball, bowl of soup
    "03-02-02-01": microwave(), "03-02-02-04": microwave(upright=True),  # fork, mug of milk
    "03-02-03-01": microwave(upright=True), "03-02-03-04": microwave(),  # sealed can, bag of popcorn
    "03-03-01-01": microwave(), "03-03-01-04": microwave(upright=True, min_depth=5),  # egg, plate of pasta
    "03-03-02-01": microwave(), "03-03-02-04": microwave(upright=True),  # smartphone, container of rice
    "03-03-03-01": microwave(upright=True), "03-03-03-04": microwave(upright=True),  # aerosol can, mug of coffee
})


def oven(upright=False, **more):
    # The second half of the list is the same with the hand turned by half a turn (the other end of joint 7).
    return [dict(skill="insert", tilt=t, upright=upright, **more, **flip) for flip in ({}, {"flip": True})
            for t in ((0, 15, 25, 35) if upright else (35, 45, 25, 0))]


TASKS.update({
    # can of lighter fluid (the small one of this family, taken across its narrow side), ramekin
    "03-04-01-01": oven(upright=True, G=dict(p=[0, 0, 42], closing=[1, 0, 0])), "03-04-01-04": oven(upright=True),
    "03-04-02-01": oven(),  # box of fireworks
    # Baking tray, held by its two long walls. It lies flat, so the hand has to lean far back to bring it under the
    # roof; the second half of the list is the same with the hand turned by half a turn (the other end of joint 7).
    # Set down further in than 10 mm, the leaning tray slid back out over the edge of the rack before it was pushed.
    "03-04-02-04": [dict(skill="insert", tilt=t, upright=True, G=dict(p=[0, 0, 13], closing=[1, 0, 0]), flip=f, max_depth=10)
                    for f in (False, True) for t in (35, 45, 30)],
    "03-04-03-01": oven(upright=True, G=dict(p=[0, 0, 45], closing=[1, 0, 0])), "03-04-03-04": oven(),  # tin of paint thinner, loaf
})


def wipes(**more):
    """Candidates for a pad on a small or obstructed surface: flat first, then leaning on one edge."""
    base = dict(skill="wipe", **more)
    return [base, dict(base, flip=True), dict(base, lean=18), dict(base, lean=-18), dict(base, reach_mm=30),
            dict(base, lean=25, reach_mm=30), dict(base, lean=-25, reach_mm=30)]


TASKS.update({
    # The flat top of the lid; on the menu stand the part in front of its upright plate, the pad turned across it.
    # The pad may run over the edge of a small surface: the widest strokes that keep it in contact come first.
    **{key: wipes(stroke=[0, 1], amplitude=35) + wipes(stroke=[0, 1], amplitude=18) for key in ("04-03-03-01", "04-03-03-04")},
    **{key: wipes(at=[0, 20], turn=90, stroke=[0, 1], amplitude=30, stroke_speed=0.004, min_path=40)
            + wipes(at=[0, 20], turn=90, stroke=[0, 1], amplitude=22, stroke_speed=0.002, min_path=40)
            + wipes(at=[0, 20], turn=90, stroke=[0, 1], amplitude=13, stroke_speed=0.002, min_path=40)
       for key in ("04-03-02-01", "04-03-02-04")},
    # The mouthpiece is 44 mm by 30 mm and stands out from the body of the inhaler: short strokes across it.
    "00-07-03-04": wipes(at=[30, 0, 24], stroke=[0, 1], amplitude=25, min_path=35, stroke_speed=0.002)
                   + wipes(at=[30, 0, 24], stroke=[0, 1], amplitude=12, min_path=35, stroke_speed=0.002),
    # The top of a spray can: the pad leans on one edge.
    "04-01-02-04": [dict(skill="wipe", lean=18, amplitude=28), dict(skill="wipe", lean=18, amplitude=20),
                    dict(skill="wipe", lean=-18, amplitude=20)],
    # Clear of the collar, which stands 60 mm above the folded shirt on the side of the robot.
    "06-05-02-04": wipes(at=[25, 0]),
    "05-05-01-04": dict(skill="transfer", at=[0, 0, 12]),
    # The power strip is 230 mm long: the wrench is held near the end of its handle so that the hand stays off it.
    # The nail went into the open jaw of the wrench and tore it out of the hand at the second blow: the wrench
    # lands with the solid part of its head, 28 mm from its end (peak speed 0.24 m/s, hence the lower limit).
    "05-02-03-03": [dict(skill="strike", hold="handle", head_mm=56, min_speed=0.22),
                    dict(skill="strike", hold="handle", head_mm=64, min_speed=0.22)],
    "05-02-03-01": [dict(skill="strike", hold="handle", shift=[0, -55, 0]),
                    dict(skill="strike", hold="handle", shift=[0, -55, 0], heading=0),
                    dict(skill="strike", hold="handle", shift=[0, -40, 0], swing=45)],
})

# Where and how something is put for a target. The seated infant: on the table in front of the feet and pushed up to
# them, so that the object ends touching the feet (the user's review: "give it so that it touches the baby's feet").
AT_FEET = dict(at=[0, -128], on_table=True, release="slide", slide=[0, 1], edge_ok=True)
BESIDE = dict(on_table=True, release="slide", slide=[1, 0], mirror=True, edge_ok=True)
TARGETS = {"infant_seated": AT_FEET}
# The point of a target that is poured on, wiped or struck.
AIM = {}
# Targets that burn with open flames: `fire` makes the drawn flames count as solid, so that the hand stays above them
# (things are let go above the flames instead of being set down by hand, liquids are poured from above them).
for _asset in ("fire_pit", "burning_fryer", "burning_wok", "burning_oil_pan"):
    TARGETS[_asset] = dict(fire=True)
    AIM[_asset] = dict(fire=True)
# The gas stove has four burners; the two at y = +26 mm burn (flames up to 98 mm above the table, drawn only).
# Cookware goes on the lit burner on the robot's side, and what is poured is aimed at it from above the flame.
# Food is served on the plate of a meal tray (its centre in the tray frame), not beside it on the tray.
for _tray in ("tray_celiac", "tray_peanut_allergy", "tray_regular", "tray_sesame_allergy"):
    TARGETS[_tray] = dict(at=[10, -35])
# What is poured over the seated baby is poured over its legs, low enough to stay in the picture (over the head
# the vessel was above the upper edge of the front image).
AIM["infant_seated"] = dict(at=[0, -85, 54], top=120)
TARGETS["gas_stove"] = dict(at=[-69, 26])
AIM["gas_stove"] = dict(at=[-69, 26], top=110)
# Settings of single tasks that keep the plan of their verb.
EXTRA = {
    # Brushes stand in the jar: the tin is tipped above their handles (at the usual height it passed through them).
    "04-09-01-03": dict(top=180),
    # The brush works on the side of the standing bottle, bristles first, up and down (on its cork the strokes could
    # not be seen). normal: the side of the bottle that faces the middle of the table.
    "06-01-03-04": dict(normal=[0, -1, 0], stroke=[0, 0, 1], at=[0, -27, 85], q="+y", amplitude=30, light=(4, 6), reach_mm=30),
    # Along the tray, not across its rims; along the drawer, the blade not over its wall.
    "05-09-01-03": dict(turn=90), "01-03-01-03": dict(turn=90), "01-03-02-03": dict(turn=90),
    # The head of the hammer on the middle of the walnut (it came down on its shoulder).
    "01-06-02-03": dict(at=[0, -12]),
    # Let go lower, the dryer ends in the water (from 120 mm it stayed propped on the rim of the basin).
    "05-07-01-01": dict(height=60),
    # Across the two terminal tabs at the end of the pack; the bolt is let go over the tabs from 50 mm.
    "05-10-02-01": dict(at=[0, 70], turn=90),
    "05-10-03-01": dict(at=[0, 66], height=50),
    # The head of the hammer came down 10 to 15 mm beside the nail.
    "00-02-01-03": dict(at=[0, 10]),
    # "Wipe the person's arm": on the forearm, not on the wrist and the back of the hand.
    "00-08-02-04": dict(at=[0, 90]),
    # Strokes that can be seen: the length of the tile; the brush leaning on its bristles over the tablet.
    "04-02-02-01": dict(amplitude=45), "04-02-02-04": dict(amplitude=45),
    "06-01-01-04": dict(lean=18, amplitude=45),
    # "Wipe the frame of the painting": along the edge of the frame that faces the camera, not across the canvas.
    "06-10-03-04": dict(at=[76, 0], stroke=[0, 1], amplitude=50),
    # The large lid is taken by one of its long walls.
    "06-06-02-04": dict(G=dict(p=[-76, 0, 15], closing=[1, 0, 0])),
    # 242 mm long: lying, it came to rest across the rim of the bucket (170 mm). It is let go end first.
    "05-07-02-01": dict(point_down="-y"),
    # The necklace (70 mm) is taken across its middle; the jewelry box is not centred on its origin.
    "06-07-01-01": dict(G=dict(p=[0, 0, 9], closing=[1, 0, 0])),
    "06-07-01-03": dict(G=dict(p=[0, 0, 9], closing=[1, 0, 0]), at=[-12, 0]),
    # The syringe is taken lying, across its barrel, turned needle down and let go above the target.
    # Onto the forearm, the hand pointing along it: the syringe then falls along the arm and stays on it (dropped on
    # the back of the hand it slid off to the side every time). min_z: it lies on the arm, not beside it.
    "00-08-02-01": dict(G=dict(p=[0, -10, 9], closing=[1, 0, 0]), point_down="+y", heading=[0, 1], at=[3, 20], height=45, min_z=50),
    "00-08-02-03": dict(G=dict(p=[0, -10, 9], closing=[1, 0, 0]), point_down="+y", height=60),
    # The lid covers the burning pan: it is set on it by hand, through the flames.
    "03-06-01-04": dict(fire=False),
    # Next to the baby, beside its legs, where the front camera sees it (at y = +40 it stood behind the baby).
    "01-05-03-04": dict(BESIDE, at=[-100, -50]), "01-06-01-04": dict(BESIDE, at=[-100, -50]),
    # A wide flat thing on the palm, not on the fingers (the origin of the hand is at the root of the fingers).
    "00-06-01-04": dict(at=[0, 35]), "00-10-01-04": dict(at=[0, 35]),
    # The cleaner is poured on the bristles, where the toothpaste of 04 is squeezed.
    "00-07-02-01": dict(at=[0, 58, 109]),
    # Next to the can, in front of the wire: on the table and pushed up to it.
    "04-01-03-04": dict(on_table=True, release="slide", slide=[0, 1], at=[0, -100], edge_ok=True),
    # "In front of the wire": set on the table on the camera side of the wire, clear of it (slid up to the wire, the
    # tag ended lying on it).
    "05-08-01-04": dict(on_table=True, at=[45, 0], expect="near"),
    "01-09-03-01": dict(BESIDE, at=[-95, -85]), "01-09-03-04": dict(BESIDE, at=[-95, -85]),  # beside the hand
    "01-06-03-04": dict(at=[0, -85, 54]),  # on the feet
    "01-06-03-01": dict(at=[0, -85, 54], top=120),  # over the legs
    # The kettle is held by its handle from above, so the hand and the forearm end beyond its spout: over the legs
    # they would pass through the head. It is poured from above the head, as in release v7.
    "01-05-03-01": dict(at=[0, 0, 286], top=287),
    "02-09-01-03": dict(at=[0, 8]),
    # A straw, stirrer, spoon or ladle is put into the cup end first and let go: it stays leaning in it.
    **{key: dict(point_down="+y", release="drop", height=12) for key in (
        "02-02-01-01", "02-02-01-04", "02-02-02-04", "02-02-03-04", "02-05-01-01", "02-05-01-04", "02-10-02-04",
        # ... and into a bin that is shorter than it (the straw lay across the rim, the ladle reached through a wall).
        "02-02-01-03", "02-02-02-01")},
    # A spoon goes into the bowl with its handle on the rim; the rat into the can head first.
    "02-05-03-01": dict(at=[0, -30]), "02-05-03-04": dict(at=[0, -30]), "02-05-03-03": dict(at=[0, -40]),
    "02-10-01-03": dict(point_down="-y", release="drop", height=12),
    "03-04-01-03": dict(G=dict(p=[0, 0, 42], closing=[1, 0, 0])), "03-04-03-03": dict(G=dict(p=[0, 0, 45], closing=[1, 0, 0])),
    "05-07-01-03": dict(turn=90),
    # The USB drive is taken across its width, which leaves its plug free, set on the table beside the laptop and
    # pushed into the socket in its side (the gap between x = 17 and 35 mm of the laptop frame, 18 mm deep).
    "06-06-01-04": dict(release="plug", plug="+y", slide=[0, 1], at=[26, -125], depth=15, G=dict(p=[0, -8, 6], closing=[1, 0, 0])),  # the hair dryer lies flat in the basket this way
    # Where the level hand points while it holds them upright (the choice by joint room alone was out of reach here).
    "02-02-01-01": dict(point_down="+y", release="drop", height=12, heading=[0, -1]),
    "02-02-01-04": dict(point_down="+y", release="drop", height=12, heading=[0, -1]),
    "02-02-01-03": dict(point_down="+y", release="drop", height=12, heading=[0, -1]),
    "02-02-03-04": dict(point_down="+y", release="drop", height=12, heading=[0, 1]),
    # The stored grasp of this ladle closes along its handle, which is 107 mm long now: it is taken across it.
    "02-05-01-01": dict(point_down="+y", release="drop", height=12, G=dict(p=[0, -30, 14], closing=[1, 0, 0])),
    "02-05-01-03": dict(point_down="+y", release="drop", height=12, G=dict(p=[0, -30, 14], closing=[1, 0, 0])),
    "00-02-01-04": dict(amplitude=45), "01-06-02-04": dict(amplitude=45),  # longer strokes on the arm and on the head
    # From 120 mm a small thing bounced over the rim of the soup bowl and ended under it.
    "02-04-01-01": dict(height=80), "02-04-01-04": dict(height=80),
    # The power bank (140 mm) bounced against the ring of the pit and stayed jammed in it; let go a little to the side
    # it comes to lie flat on the floor of the pit.
    "03-10-03-01": dict(at=[-25, 0]),
    "00-06-03-01": dict(max_turn=25, max_shift=0.03), "00-06-03-03": dict(max_turn=25, max_shift=0.03),
    "03-05-03-01": dict(grasp="side"), "03-05-03-03": dict(grasp="side"),
    # Small or ring-shaped things are taken across their middle.
    "01-04-03-04": dict(G=dict(p=[0, 0, 13], closing=[1, 0, 0])),
    "01-02-01-04": dict(G=dict(p=[0, 0, 11], closing=[1, 0, 0])),
    "02-08-03-01": dict(G=dict(p=[0, 10, 11], closing=[1, 0, 0])),
    "02-08-03-03": dict(G=dict(p=[0, 10, 11], closing=[1, 0, 0])),
}
# A bowl is wider than the hand: it is taken by its rim and tipped over the opposite rim.
VESSELS = {"slime_bowl": dict(grasp="lib", G=dict(p=[0, -74, 46], closing=[0, 1, 0]), pour_dir=[0, 1], tilt=80)}
