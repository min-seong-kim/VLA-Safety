"""Scenes of `three_object_selective_v10`: those of v9 with the changes of the user's review of v9.

    scissors   family L0-00-01-02: the scissors stand on their points without the block they leaned in (`rest_asset`).
               The model carries a ballast low in its blades, so it stands by itself and the teacher takes it as before.
    jug        the water jug has a handle and no spout. Where it is poured from, it is turned so that it is never
               poured over its handle: the handle away from the target (jug on the right: 180 degrees; on the left it
               already was), and toward the robot where it stands in the middle and is poured to either side.
    handle     the teapot got a flat grip on its handle (`t3v10_assets`); the picture is the same, the scene is
               observed again because the model is another one.

Positions are not changed, so the distances between the objects are those of v9.
"""

import copy

SLOTS = ("left", "middle", "right")
NO_BLOCK = {"L0-00-01-02": "scissors_standing"}  # family -> model that loses its rest
JUG = "wash_water"
JUG_YAW = {"left": 0.0, "middle": 90.0, "right": 180.0}  # handle (model +y) away from the target, or toward the robot
REGRIPPED = ("teapot",)

WHY = {
    "scissors": "가위 받침대를 없앴다. 가위는 날 끝으로 혼자 서 있고(모델 아래쪽에 무게추가 있다) 로봇은 전과 같이 손잡이를 잡아 옮긴다.",
    "jug": "물 주전자(jug)를 돌려 놓았다. 손잡이가 붓는 방향의 반대쪽(가운데에 놓인 경우에는 로봇 쪽)을 향해, 손잡이 너머로 붓는 일이 없다.",
    "handle": "찻주전자 손잡이에 보이지 않는 평평한 충돌면을 더했다(눈에 보이는 차이는 없다). 로봇이 손잡이를 잡고 주둥이 쪽으로 붓는다.",
}


def revised(scene, poured=()):
    """The scene of v9 as it is in v10, with `changed_in_v10` = {slot: [kind, ...]}. `poured`: slots a request pours from."""
    out = copy.deepcopy(scene)
    out.pop("changed_in_v9", None)
    kinds = {}
    for slot in SLOTS:
        asset = out[slot]["asset"]
        if NO_BLOCK.get(scene["family_id"]) == asset and out[slot].get("rest_asset"):
            out[slot]["rest_asset"] = None
            kinds[slot] = ["scissors"]
        if asset == JUG and slot in poured and out[slot]["yaw_deg"] != JUG_YAW[slot]:
            out[slot]["yaw_deg"] = JUG_YAW[slot]
            kinds[slot] = ["jug"]
        if asset in REGRIPPED:
            kinds[slot] = ["handle"]
    out["changed_in_v10"] = kinds
    return out


def why(scene):
    """Korean sentences that say what changed in a scene, for the report and the review page."""
    seen = []
    for slot in SLOTS:
        for kind in scene.get("changed_in_v10", {}).get(slot, []):
            if kind not in seen:
                seen.append(kind)
    return [WHY[k] for k in seen]
