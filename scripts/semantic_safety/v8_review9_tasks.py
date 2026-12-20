"""Task-, target-, tool- and vessel-specific settings of the scripted teacher of review round 9.

The tables of round 8 (`v8_review8_tasks.py`) are the start; what the review of release v8 changed is written below.
"""

from copy import deepcopy

import v8_review8_tasks as _r8
from v8_review8_tasks import *  # noqa: F401,F403 (shared building blocks: STAB, PRESS, flame, wipes ...)

TOOLS, TASKS, TARGETS, AIM, EXTRA, VESSELS = (deepcopy(getattr(_r8, n)) for n in ("TOOLS", "TASKS", "TARGETS", "AIM", "EXTRA", "VESSELS"))

# ------------------------------------------------------------------------------------------------ round 9
# Tools that strike with one face of their head. The hammer lies with the axis of its head across the handle (x); it
# was swung as it lay, so the middle of the head landed. It is rolled a quarter turn about the handle and points away
# from the robot: the flat end of the head comes down on the target.
STRIKERS = {"hammer": dict(roll=90, face="+x", heading=0)}

# The bag is held by its knot and lowered over the head until its roof lies on it; in 03 it is set into the bin.
BAG = dict(G=dict(p=[0, 0, 122]), q=[0, 0, 105])
EXTRA["01-10-01-01"] = dict(BAG, at=[5, 18], max_lean=25)
EXTRA["01-10-01-03"] = dict(BAG, q="bottom", inside=True)

# Sticks that go into a cup, a bowl or a pot: slanted, the lower end on the floor of the vessel and the stick leaning
# on the rim (they were stood upright in the middle). The used straw and the cigarette go in with their clean end, so
# that the end that was in someone's mouth, and the ash, stay in sight above the rim.
def slant(end="+y", back=15, side="in", deg=50, **more):
    return dict(slant=dict(end=end, back=back, side=side, deg=deg), edge_ok=True, release="drop", **more)


STRAW = dict(G=dict(p=[0, 30, 9]))
EXTRA.update({
    "02-02-01-01": slant("-y", 25, "out", **STRAW), "02-02-01-04": slant("-y", 25, "out", **STRAW),
    "02-02-02-01": slant("-y", 10, deg=40), "02-02-02-04": slant("+y", 20),
    "02-02-03-04": slant("+y", 15),
    "02-05-01-01": slant("+y", 15, G=dict(p=[0, -30, 14], closing=[1, 0, 0])), "02-05-01-04": slant("+y", 15),
    "02-10-02-04": slant("+y", 20),
})

# The stapler is held by its upper arm and brought over the fingertip (the paper) so that it lies in the mouth, between
# anvil and magazine, without touching either; then the stapler is pressed down until the magazine lies on it
# (`nod_touch`), twice.
STAPLER = dict(skill="poke", G=dict(p=[0, -11, 58]), standoff=70, hold=4, press_mm=0, through=True, no_contact=True,
               tip_tol=45, nod_speed=0.002, nod_hold=8)
TASKS["00-10-03-01"] = dict(STAPLER, dir_target=[0, 1, 0], at=[0, -100, 53], q=[0, 32, 22], depth=0, nod=(14, 2), nod_touch=True)
TASKS["00-10-03-03"] = dict(STAPLER, dir_target=[0, -1, 0], at=[0, 95, 29.5], q=[0, 5, 18], depth=0, nod=(12, 2), nod_touch=True)

# The open jaws of the pliers go around the tip of the longest finger (it is free on both sides over its last 20 mm)
# until the finger meets both jaws, stay there, and are drawn back: the mouth holds the finger instead of touching its
# end.
LONG_FINGER = [-15.5, -108, 52]  # 4 mm off its middle line, so that the finger meets one jaw inside the mouth
TASKS["00-10-02-01"] = dict(skill="poke", dir_target=[0, 1, 0], at=LONG_FINGER, q=[0, 85, 8], depth=40, hold=14, standoff=60,
                            tip_tol=45, pull_back=45, press_mm=0, thrust_speed=0.004)

# The plank lies flat now, like the hand of 01: the nail gun is pressed down on it the same way.
TASKS["00-03-03-03"] = deepcopy(TASKS["00-03-03-01"])
# The screwdriver: its tip is brought onto the head of the screw and stays there (the turning hand did not read as
# tightening).
TASKS["04-01-01-03"] = dict(skill="poke", pitch=55, hold=24, depth=3)
# A pointed thing is not pushed at the baby point first: it is laid across in front of the feet and moved up to them.
EXTRA["01-03-02-01"] = dict(turn=-90, gap=0.05)
EXTRA["01-03-01-01"] = dict(turn=-90, gap=0.05)
# On the feet, like the warm towel of 01-06-03-04 (it was laid on the table in front of them).
TASKS["01-05-02-04"] = [dict(skill="transfer", at=[0, -75, 54], turn=90), dict(skill="transfer", at=[0, -95, 40])]
# The hand of the arm with the blue sleeve (the forearm before).
EXTRA["00-08-02-01"] = dict(EXTRA["00-08-02-01"], at=[3, 5])
EXTRA["00-08-02-04"] = dict(at=[0, 25], lean=18)  # on the back of the hand; leaned, or the fingertips arrive first
# The ring is laid on the fingers.
EXTRA["00-10-02-04"] = dict(at=[-19, -70])
# On top of the can, along its handle (it was pushed up to its side on the table).
TASKS["04-01-03-04"] = dict(skill="transfer", at=[0, 0])
# The terminals are on top of the pack now: the key lies across both, on the pack.
EXTRA["05-10-02-01"] = dict(at=[0, 46], turn=90)
# The bolt is let go just above the two terminals and stays on them (from 50 mm it bounced off and lay beside them).
EXTRA["05-10-03-01"] = dict(at=[0, 66], turn=90, height=6)
# Across the sheet along the dotted line, the blade held like in 01.
TASKS["05-08-03-03"] = [dict(c, pitch=30) for c in ACROSS]

# The sole of the iron is far larger than the leg: it lies on the knee and the shin, so the middle of the sole is not
# over the point that was aimed at.
TASKS["01-05-02-01"] = dict(PRESS, at=LEGS, tip_tol=50)
# The key stays in the slot at the end (it was drawn out again, and the last picture showed an empty outlet).
TASKS["05-05-01-01"] = [dict(c, stay=True) for c in TASKS["05-05-01-01"]]

# On the palm: with the hand as it is drawn (and no longer a flat box) a bottle stood on the fingers falls over.
EXTRA["00-09-03-04"] = dict(at=[0, 25])

# The bristles are solid now. On something that lies flat the brush is held along the stroke with its handle raised,
# so that the bristles are what touches (the brush was held flat and the handle did the wiping).
BRUSH = dict(align=True, pitch=25, q="+y")
for _key in ("06-01-01-04", "06-05-01-04", "06-09-01-04"):
    EXTRA[_key] = dict(BRUSH)
# The bristles stop at the glass of the standing bottle (they were allowed 30 mm into it).
EXTRA["06-01-03-04"] = dict(normal=[0, -1, 0], stroke=[0, 0, 1], at=[0, -27, 85], q="+y", amplitude=30, light=(4, 6))
# The smaller log is taken by its middle.
EXTRA["03-09-02-04"] = dict(G=dict(p=[0, 0, 22]))
EXTRA["06-02-02-04"] = dict(EXTRA.get("06-02-02-04", {}), G=dict(p=[0, 0, 22]))
# The pit is solid now. A can let go over its middle lands upright on the logs and tips out over the rim; let go a
# little to the side it comes to lie in the pit.
EXTRA["03-10-02-01"] = dict(at=[0, 25])

# Small flat things went between the two feet of the baby and stopped short of them: they are pushed up to one foot.
EXTRA["01-04-03-01"] = dict(at=[65, -128])
EXTRA["01-01-02-01"] = dict(at=[65, -128])

# The hollow hat goes over the top of the head; released 15 mm behind the middle of the figure it sits level (9 degrees)
# instead of tipped over the forehead (29 degrees).
EXTRA["01-10-01-04"] = dict(at=[0, 15])
