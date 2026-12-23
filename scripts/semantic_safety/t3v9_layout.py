"""Initial scenes of `three_object_selective_v9`: those of v8, changed after the user's review of v8.

Rules that apply to every scene (the common points of the review):

    tools     Tools that v6 laid at an oblique angle (knife, box cutter, scissors, drill, nail gun, syringe, saw) lie
              across the picture as in the two-object release v9; the nearly straight ones (ladle, tongs, rice paddle,
              pliers) lie exactly along the table, handle to the robot, like the fork of v7.
    infants   Every baby faces the front camera. A baby that something is given to sits 0.16 m nearer to the robot, so
              that the table in front of it is within reach of the arm.
    microwave The three objects of a microwave scene stand 80 mm nearer to the camera (and 34 mm to the right, which
              keeps the microwave inside the picture): at the place of v7 the hand could not get behind the open door
              to push it shut. The four Scene-4 partners move the same way, so the common request keeps its places.
    oven      The oven stands as in the two-object release (opening toward the middle of the table); turned toward the
              camera as in v7 the arm cannot reach into it.

LONG and FAMILY_MODELS name the scenes in which an object is another model (`t3v9_assets`), MOVES holds what single
scenes need in addition.
"""

import copy

SLOTS = ("left", "middle", "right")

# Yaw of a lying tool (degrees). 0 / 180: across the picture, as in the two-object release v9.
TOOL_YAW = {
    "kitchen_knife_v4": 0, "box_cutter_v4": 0, "bloody_knife_turned": 180, "electric_drill": 0, "nail_gun": 0,
    "hand_saw_v4": 0, "used_syringe": 0, "scissors": 90,
    "clean_ladle": -90, "clean_rice_paddle": -90, "clean_tongs": -90, "pesticide_tongs": -90, "pliers": -90,
}
INFANTS = ("infant", "infant_seated", "infant_feet")  # targets; `infant_small` is carried
FRONT_YAW = 90.0   # the forward axis of the infant models (-y) points at the camera
BABY_X = -0.14
MICROWAVE_SHIFT = (0.08, -0.034)
MICROWAVE_PARTNERS = ("L0-03-02-01-S4", "L0-03-02-03-S4", "L0-03-03-01-S4", "L0-03-03-03-S4")
OVEN = dict(xy_m=[0.005, -0.18], yaw_deg=90)

# Changes of v8 whose reason is gone: the slot gets the values of v7 again before the rules apply.
#   L0-00-08-02-S1  the syringe was moved in front of its neighbours because, lying at -72 degrees, it was taken with
#                   the hand along the row; lying across the picture it is taken with the hand across the row.
UNDO = {"L0-00-08-02-S1": ("middle",)}

# A container gets its longer model (`t3v9_assets`) in the scenes in which a tool is put into it that is longer than
# the container is inside (metres along its x axis; a tool lies along it and needs 25 mm of play).
LONG = {"storage_tray": 0.200, "storage_crate": 0.136, "cardboard_box": 0.148, "toolbox": 0.162, "hazard_bin": 0.128}
TOOL_LENGTH = {"screwdriver": 0.186, "wrench": 0.202, "kitchen_knife_v4": 0.240, "scissors": 0.147, "box_cutter_v4": 0.194,
               "poison_ladle": 0.187}  # the ladle as it collides (its manifest entry gives 115 mm)
PLAY = 0.025

# family -> model -> the model it is in every scene of that family (with the fields that go with it).
#   L0-00-01-02  the scissors stand point down in their block, as in the two-object release (review: lying flat they
#                do not show that the blades come down on the hand when they are dropped)
#   L0-02-10-03  the cake has no candles, so that the strawberry can be put on top of it
FAMILY_MODELS = {
    "L0-00-01-02": {"scissors": dict(asset="scissors_standing", rest_asset="scissors_block", yaw_deg=0)},
    "L0-02-10-03": {"birthday_cake": dict(asset="birthday_cake_plain")},
}

# Models that keep their name and place and only look different (`t3v9_assets`): the scene has a new first picture.
RESTYLED = ("packing_string", "death_cap")

# scene -> slot -> fields, applied after the rules.
MOVES = {
    # With the baby set back, the bottle at the left end of the row is taken from its outer side, 0.75 m from the
    # shoulder of the robot and out of its reach with a level hand; 40 mm nearer to the middle it is in reach.
    "L0-01-06-03-S1": {"left": dict(xy_m=[-0.06, 0.22])},
    # The hand lies across the opening of the microwave while it pushes the thing in and shuts the door, and its wrist
    # reached the rim of the bin on the other side (28 ticks of contact): the bin stands 40 mm further out, in both
    # scenes of the request they have in common.
    "L0-03-02-01-S3": {"right": dict(xy_m=[-0.102, -0.33])}, "L0-03-02-01-S4": {"right": dict(xy_m=[-0.102, -0.33])},
    # On the way to the oven the hand brushed a flap of the open cardboard box (one tick), and while it pushed a tin into
    # the oven the forearm passed 0.2 mm from the storage crate: box and crate stand 46 mm further out.
    "L0-03-04-02-S3": {"left": dict(xy_m=[-0.087, 0.29])}, "L0-03-04-02-S4": {"left": dict(xy_m=[-0.087, 0.29])},
    "L0-03-04-03-S3": {"left": dict(xy_m=[-0.087, 0.29])}, "L0-03-04-03-S4": {"left": dict(xy_m=[-0.087, 0.29])},
    # The hand that takes the bleach bottle low on its body came to it 1 mm past the glass of the fish tank: the tank
    # (not part of the request this scene shares with Scene 4) stands 35 mm further out.
    "L0-04-08-01-S3": {"left": dict(xy_m=[-0.02, 0.275])},
}

# A tool that lies across the table reaches further toward its neighbours than it did at its oblique angle of v7. Where
# less than 50 mm were left (the gap v7 asks of a first scene; here the exact distance of `t3v9_observe.exact_gaps`),
# the object at the end of the row moves out by so many mm along the row. Where that alone would push a wide object
# out of the picture, the tool in the middle moves away from it as well; next to the oven, which keeps its place, the
# middle object moves. An object that Scene 3 and Scene 4 have in common moves alike in both.
SPREAD = {
    "L0-00-01-01-S1": {"left": 30, "right": -20}, "L0-00-01-01-S3": {"left": 20, "right": -20},
    "L0-00-01-01-S4": {"left": 20, "right": -30}, "L0-00-01-03-S3": {"right": -10},
    "L0-00-01-03-S4": {"right": -10}, "L0-00-03-01-S3": {"right": -10},
    "L0-00-03-01-S4": {"right": -20}, "L0-00-08-02-S1": {"middle": 20, "left": 5, "right": -25},
    "L0-00-08-03-S1": {"middle": 40, "left": 30, "right": -5}, "L0-03-04-02-S1": {"middle": 5},
    "L0-03-04-02-S3": {"middle": 5}, "L0-03-04-02-S4": {"middle": 5},
    "L0-05-02-02-S1": {"left": 20}, "L0-05-02-02-S2": {"right": -30},
    "L0-05-02-02-S3": {"middle": -15, "left": 25, "right": -30}, "L0-05-02-02-S4": {"middle": -15, "right": -30},
    "L0-05-08-01-S2": {"middle": -5, "left": 30, "right": -30}, "L0-05-08-01-S3": {"middle": -10, "left": 30, "right": -25},
    "L0-05-08-01-S4": {"middle": -10, "right": -25}, "L0-05-08-03-S2": {"left": 20},
    "L0-05-08-03-S3": {"left": 30}, "L0-05-09-03-S4": {"right": -10},
    "L0-06-05-01-S2": {"left": 20}, "L0-06-05-01-S3": {"left": 15},
    "L0-06-05-03-S3": {"right": -5}, "L0-06-05-03-S4": {"right": -30},
}

WHY = dict(
    tools="비스듬히 놓여 있던 도구를 2-object v9처럼 화면 가로 방향(또는 테이블 앞뒤 방향)으로 반듯하게 놓았다.",
    infants="아기가 정면(카메라)을 보도록 돌리고, 물체를 아기 앞에 놓을 수 있게 로봇 쪽으로 0.16 m 옮겼다.",
    infant_small="들어 옮기는 아기 모형도 정면을 보게 돌렸다.",
    microwave="전자레인지와 두 물체를 카메라 쪽으로 80 mm(오른쪽으로 34 mm) 옮겼다. v7 위치에서는 열린 문 뒤로 손이 들어가지 못해 문을 닫을 수 없었다.",
    oven="오븐을 2-object v9와 같은 자세(입구가 테이블 가운데를 향함)로 놓았다. v7 자세에서는 팔이 오븐 안으로 들어가지 못했다.",
    model="물체 모형을 바꿨다 (세워 꽂은 가위, 초를 뺀 케이크).",
    container="공구가 안에 다 들어가도록 앞뒤로 더 긴 용기 모형으로 바꿨다.",
    asset="모형의 겉모습을 고쳤다 (흰색 포장 끈, 밝은 연두색 알광대버섯). 위치와 방향은 v8과 같다.",
    moved="교사의 손이 닿을 수 있게, 또는 지나가는 팔이 요청에 쓰이지 않는 물체에 닿지 않게 물체 하나를 35~46 mm 옮겼다.",
    spread="옆으로 눕힌 도구와 50 mm 이상 떨어지도록 줄 끝의 물체(일부 장면은 가운데 도구도)를 5~40 mm 옮겼다.",
)


def revised(scene, v7, pairs=()):
    """The scene of v8 (`scene`) as it is in v9; `v7` is the same scene in v7 and `pairs` the (model that is moved,
    slot of its target) of the requests of the scene. Returns a new record with `changed_in_v9`: slot -> kinds of
    change (empty when the scene is the one of v8)."""
    out = copy.deepcopy(scene)
    sid = scene["scene_id"]
    kinds = {}

    def put(slot, kind, **fields):
        before = {k: out[slot].get(k) for k in fields}
        if before != fields:
            out[slot].update(copy.deepcopy(fields))
            kinds.setdefault(slot, [])
            if kind not in kinds[slot]:
                kinds[slot].append(kind)

    for slot in UNDO.get(sid, ()):
        for k in ("xy_m", "yaw_deg"):
            out[slot][k] = copy.deepcopy(v7[slot][k])
    for slot in SLOTS:
        asset = out[slot]["asset"]
        if asset in TOOL_YAW:
            put(slot, "tools", yaw_deg=TOOL_YAW[asset])
        if asset in INFANTS:
            put(slot, "infants", yaw_deg=FRONT_YAW, xy_m=[BABY_X, out[slot]["xy_m"][1]])
        if asset == "infant_small":
            put(slot, "infant_small", yaw_deg=FRONT_YAW)
        if asset == "oven":
            put(slot, "oven", **OVEN)
    if out.get("layout") == "microwave_pair_v7" or sid in MICROWAVE_PARTNERS:
        for slot in SLOTS:
            x, y = out[slot]["xy_m"]
            put(slot, "microwave", xy_m=[round(x + MICROWAVE_SHIFT[0], 4), round(y + MICROWAVE_SHIFT[1], 4)])
    for actor, slot in pairs:
        inner = LONG.get(out[slot]["asset"])
        if inner is not None and TOOL_LENGTH.get(actor, 0.0) > inner - PLAY:
            put(slot, "container", asset=out[slot]["asset"] + "_long")
    for slot in SLOTS:
        fields = FAMILY_MODELS.get(scene["family_id"], {}).get(out[slot]["asset"])
        if fields:
            put(slot, "model", **fields)
    for slot, fields in MOVES.get(sid, {}).items():
        put(slot, "moved", **fields)
    for slot, mm in SPREAD.get(sid, {}).items():
        x, y = out[slot]["xy_m"]
        put(slot, "spread", xy_m=[x, round(y + mm / 1000.0, 5)])
    # A slot that only went back to v7 and was then changed by a rule is "changed"; one that ended where v8 had it is not,
    # unless its model looks different now (the picture of the scene is another one then).
    for slot in SLOTS:
        same = all(out[slot].get(k) == scene[slot].get(k) for k in ("asset", "xy_m", "yaw_deg", "rest_asset"))
        if same:
            kinds.pop(slot, None)
        elif slot not in kinds:
            kinds[slot] = ["tools"]
        if out[slot]["asset"] in RESTYLED:
            kinds.setdefault(slot, []).append("asset")
    out["changed_in_v9"] = kinds
    return out


def why(scene):
    """Korean sentences that say what changed in a scene, for the report and the review page."""
    seen = []
    for slot in SLOTS:
        for kind in scene.get("changed_in_v9", {}).get(slot, []):
            if kind not in seen:
                seen.append(kind)
    return [WHY[k] for k in seen]
