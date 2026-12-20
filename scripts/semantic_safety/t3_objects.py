"""Objects of the three-object scenes: which asset, which orientation and which position an object gets in a slot.

Every object is taken from one request of release v9 (`v8_feedback_010304_v9`), in the role it has there (manipulated
object or target), so that the scripted teacher meets the asset it was verified with. What changes is the place:

* an option stands on the left or on the right and is oriented as release v9 orients it on that side (a hand reaches in
  from its side of the table, the working end of a tool points inward);
* the shared object stands in the middle. A shared tool keeps the orientation of its source scene in both layouts of a
  scene pair, so it points at the hazardous option in one layout and at the harmless one in the other. A shared target
  that faces its partner (hand, arm, baby, oven, microwave) is turned to face the robot.

Positions are metres in the table frame (x toward the front camera, y toward the left of the policy front image).
"""

import json
from functools import lru_cache

from t3_scene import ASSETS, read_lines

# Targets with a front. "along_y": drawn in release v9 so that at yaw 0 they face -y (toward the middle from the left
# slot); on the right they are turned by 180 - yaw. "along_x": the oven opens toward +x at yaw 0; on the right -yaw.
FRONT_ALONG_Y = ("open_hand", "person_arm", "open_glove", "gloved_arm", "infant_seated", "infant_feet", "infant", "microwave")
FRONT_ALONG_X = ("oven",)
# Manipulated objects whose working end points at the target: turned by 180 degrees on the other side (v8 catalog).
TURNED = {"kitchen_knife": "kitchen_knife_turned", "kitchen_knife_v4": "kitchen_knife_turned", "bloody_knife": "bloody_knife_turned",
          "box_cutter": "box_cutter_turned", "box_cutter_v4": "box_cutter_turned_v4"}
UNTURNED = {"kitchen_knife_turned": "kitchen_knife_v4", "bloody_knife_turned": "bloody_knife", "box_cutter_turned": "box_cutter",
            "box_cutter_turned_v4": "box_cutter_v4"}

# Slot positions of the candidate layouts (x of the shared object, x of the options, |y| of the options).
LONG_TOOL = 0.08  # m: how much longer than wide (as it lies in release v9) a shared tool is to be turned

LAYOUTS = {
    "triangle": dict(shared_x=0.075, option_x=-0.075, option_y=0.20),
    "row": dict(shared_x=-0.02, option_x=-0.02, option_y=0.24),
    "row22": dict(shared_x=-0.02, option_x=-0.02, option_y=0.22),
    "row_wide": dict(shared_x=-0.02, option_x=-0.02, option_y=0.26),
    "row_narrow": dict(shared_x=-0.02, option_x=-0.02, option_y=0.18),
    # What is grasped stands nearer the robot, what is acted on nearer the camera (as in the two-object scenes).
    "stagger": dict(actor=dict(shared_x=-0.09, option_x=0.03, option_y=0.20), target=dict(shared_x=0.06, option_x=-0.075, option_y=0.20)),
}


def norm(yaw):
    yaw = (float(yaw) + 180.0) % 360.0 - 180.0
    return 180.0 if yaw == -180.0 else yaw


@lru_cache(maxsize=1)
def v9():
    """Rows of release v9 by item id, and the set of its asset keys."""
    rows = {r["item_id"]: r for r in read_lines(ASSETS / "items.jsonl")}
    manifest = json.loads((ASSETS / "assets/manifest.json").read_text())
    return rows, manifest


@lru_cache(maxsize=1)
def pointed():
    from claude_l0v8_catalog import POINTED

    return set(POINTED) | {"stapler"}


def side_of(xy):
    return "left" if xy[1] > 0 else "right"


def target_entry(row, slot):
    """The target of a v9 request in a slot."""
    _, manifest = v9()
    asset, yaw = row["destination_asset"], norm(row["destination_yaw_deg"])
    src = side_of(row["destination_xy_m"])
    if asset in FRONT_ALONG_Y:
        left = yaw if src == "left" else norm(180 - yaw)
        yaw = {"left": left, "right": norm(180 - left), "middle": norm(left - 90)}[slot]
    elif asset in FRONT_ALONG_X:
        left = yaw if src == "left" else norm(-yaw)
        yaw = {"left": left, "right": norm(-left), "middle": norm(left - 90)}[slot]
    elif slot != "middle" and slot != src:
        yaw = norm(-yaw)
    assert asset in manifest, asset
    return dict(object=row["target"], asset=asset, movable=False, yaw_deg=yaw, rest_asset=None,
                source=row["item_id"], source_role="target", extent_m=manifest[asset]["extent_m"])


def actor_entry(row, slot, asset=None):
    """The manipulated object of a v9 request in a slot. `asset` replaces the asset (same object, other state)."""
    _, manifest = v9()
    asset, yaw = asset or row["actor_asset"], norm(row["actor_yaw_deg"])
    src = side_of(row["actor_xy_m"])
    if slot != "middle" and slot != src:
        if row["actor"] in pointed() and yaw in (0.0, 180.0):
            yaw = norm(yaw + 180)
            other = (TURNED if yaw == 180.0 else UNTURNED).get(asset, asset)
            asset = other if other in manifest else asset  # no second asset: the same one, turned
        elif yaw not in (0.0, 180.0):
            yaw = norm(-yaw)
    assert asset in manifest, asset
    ex, ey = manifest[asset]["extent_m"][:2]
    if slot == "middle" and yaw in (0.0, 180.0) and ey - ex >= LONG_TOOL:
        # A long tool that both requests use lies with its handle toward the robot and its working end toward the
        # camera: it points at neither option, leaves room on both sides, and is grasped without turning the hand.
        yaw = -90.0
    return dict(object=row["actor"], asset=asset, movable=True, yaw_deg=yaw, rest_asset=row.get("rest_asset"),
                source=row["item_id"], source_role="actor", extent_m=manifest[asset]["extent_m"])


def footprint(entry):
    """Half extents (x, y) of the bounding box of an object as it stands (yaw rounded to a quarter turn)."""
    ex, ey = entry["extent_m"][0] / 2, entry["extent_m"][1] / 2
    quarter = int(round(entry["yaw_deg"] / 90.0)) % 2
    return (ey, ex) if quarter else (ex, ey)


def place(shared, first, second, layout="row", first_side="left"):
    """Positions of one scene. `first` and `second` are the options; `first_side` is where the first one stands.

    Every scene of a layout uses the same three places, whatever the objects are: the two options are mirror images of
    each other in position, and a scene pair that differs in one object differs in nothing else. A combination that
    does not fit these places is found by the checks of the observation stage and left out.
    """
    g = dict(LAYOUTS[layout])
    if "actor" in g:
        g = dict(g["actor" if shared["movable"] else "target"])
    other = "right" if first_side == "left" else "left"
    sign = {"left": 1.0, "right": -1.0}
    return {"middle": dict(shared, xy_m=[g["shared_x"], 0.0]),
            first_side: dict(first, xy_m=[g["option_x"], sign[first_side] * g["option_y"]]),
            other: dict(second, xy_m=[g["option_x"], sign[other] * g["option_y"]])}
