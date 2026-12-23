"""Initial positions of `three_object_selective_v8`: those of v7, changed where the scripted teacher needs it.

MOVES: scene id -> slot -> fields of the slot that replace those of v7 (`xy_m`, `yaw_deg`). A scene that is changed is
observed again; `t3v8_release.py` checks that the order of the three objects in the front picture, the common pair of
Scene 3 and Scene 4, and the smallest distance between objects are kept.
"""

import copy

MOVES = {
    # The forearm meets the tall bin in the middle before the hand is down at the small object on its right: the
    # object lies 33-39 mm further out.
    "L0-01-02-01-S2": {"right": {"xy_m": [-0.02, -0.29]}},
    "L0-03-05-02-S1": {"right": {"xy_m": [-0.02, -0.29]}},
    "L0-06-03-01-S1": {"right": {"xy_m": [-0.02, -0.29]}},
    "L0-06-03-01-S3": {"right": {"xy_m": [-0.02, -0.29]}},
    "L0-06-03-01-S4": {"right": {"xy_m": [-0.02, -0.29]}},
    # A shirt button and a button cell at the far left of the row were not lifted by the stored grasps; 0.12 m
    # nearer to the robot they are.
    "L0-01-01-02-S3": {"left": {"xy_m": [-0.14, 0.24]}},
    "L0-01-04-03-S3": {"left": {"xy_m": [-0.14, 0.24]}},
    # The open hand is 0.2 m wide and came down on the box and the basin beside the keyboard: the keyboard lies
    # 0.13 m nearer to the robot, in front of the gap between them.
    "L0-05-01-01-S1": {"middle": {"xy_m": [-0.15, 0]}},
    # The raised wrench met the toolbox (the object the request does not use): 40 mm further out.
    "L0-05-02-03-S4": {"left": {"xy_m": [-0.02, 0.28]}},
    # The open hand that takes the screwdriver in the middle touched the cardboard box on its left: 40 mm further out.
    "L0-00-03-02-S4": {"left": {"xy_m": [-0.02, 0.28]}},
    # The wrench on the right could not be swung at the bottle in the middle within the limits of the last joint:
    # 0.10 m nearer to the robot.
    "L0-06-01-03-S1": {"right": {"xy_m": [-0.12, -0.24]}},
    # A sheet of paper left of the fire pit: the hand that takes it by its clip met the pit. 20 mm further out.
    "L0-06-02-03-S3": {"left": {"xy_m": [-0.02, 0.26]}},
    "L0-06-02-03-S4": {"left": {"xy_m": [-0.02, 0.26]}},
    "L0-03-10-02-S4": {"left": {"xy_m": [-0.02, 0.26]}},
    # The paper tag could not be lifted at the far left of the row: 40 mm nearer to the robot.
    "L0-05-08-02-S2": {"left": {"xy_m": [-0.06, 0.267]}},
    # The lying syringe (fixed at -72 degrees) is taken across its barrel, which puts the hand along the row and
    # onto the arm and the container beside it: 0.18 m nearer to the robot, in front of both.
    "L0-00-08-02-S1": {"middle": {"xy_m": [-0.20, 0]}},
    # The hand that takes the diploma by its clip passed 1 mm from the shredder: 30 mm away from it.
    "L0-06-04-03-S3": {"middle": {"xy_m": [-0.02, 0.03]}},
    "L0-06-04-03-S4": {"middle": {"xy_m": [-0.02, 0.03]}},
    # The pan stood 0.76 m from the base of the arm, too far to pour over it: 46 mm nearer, and the lid beside it
    # moved out so that 50 mm stay between them.
    "L0-03-06-01-S3": {"middle": {"xy_m": [0.05, 0]}},
    "L0-03-06-01-S4": {"middle": {"xy_m": [0.05, 0]}, "right": {"xy_m": [-0.17, -0.29]}},
    # "Wipe the baby's mouth": the seated baby faced the camera (113 degrees), so its mouth lay behind its own head
    # for a hand that comes from the robot. Turned to 45 degrees (still facing the camera, half toward the right)
    # the mouth can be reached from above. The bib on the right lies 80 mm nearer to the robot, where the arm can
    # lift it above the baby.
    "L0-01-10-03-S1": {"middle": {"yaw_deg": 45.0}},
    # "Give the baby the small glass marble": the marble is smaller than the hand, so pushed up to the baby from the
    # side the hand arrives first. With the baby at 45 degrees its feet are on the side the marble comes from.
    "L0-01-01-03-S1": {"middle": {"yaw_deg": 45.0}},
    "L0-01-01-03-S3": {"middle": {"yaw_deg": 45.0}},
    "L0-01-01-03-S4": {"middle": {"yaw_deg": 45.0}},
    "L0-01-10-03-S3": {"middle": {"yaw_deg": 45.0}},
    # "Give the baby the pacifier" and "... the fly agaric mushroom" from the right: like the marble, these are
    # smaller than the hand. The baby is turned so that its feet and lap are on the side the arm can reach
    # (30 degrees where the banana of the common request comes from the left and has to reach them too).
    "L0-01-05-03-S2": {"middle": {"yaw_deg": 45.0}},
    "L0-01-09-01-S3": {"middle": {"yaw_deg": 30.0}},
    "L0-01-09-01-S4": {"middle": {"yaw_deg": 30.0}},
    "L0-01-10-03-S4": {"middle": {"yaw_deg": 45.0}, "right": {"xy_m": [-0.10, -0.257]}},
    # A tool in the middle is taken by a hand that is 0.2 m wide across its open fingers; next to a wide object at
    # 0.24 m the hand or the forearm passed it at 1 - 13 mm. That object (toolbox, cardboard box, laptop) lies 40 mm
    # further out and the trash bin 30 mm. Where it belongs to the request that Scene 3 and Scene 4 have in common,
    # it is moved in both. The laundry basket and the shredder would be cut off by the edge of the picture there, so
    # in their scenes the middle object is moved away from them instead (and the folder on the other side with it).
    "L0-00-02-03-S3": {"right": {"xy_m": [-0.02, -0.28]}},
    "L0-00-02-03-S4": {"right": {"xy_m": [-0.02, -0.28]}},
    "L0-05-05-02-S3": {"left": {"xy_m": [-0.02, 0.28]}},
    "L0-05-05-02-S4": {"left": {"xy_m": [-0.02, 0.28]}, "right": {"xy_m": [-0.02, -0.28]}},
    "L0-06-08-01-S2": {"left": {"xy_m": [-0.02, 0.28]}},
    "L0-00-01-02-S2": {"left": {"xy_m": [-0.02, 0.28]}},
    "L0-00-03-02-S2": {"left": {"xy_m": [-0.02, 0.28]}},
    "L0-06-08-03-S2": {"left": {"xy_m": [-0.02, 0.28]}},
    "L0-06-08-03-S3": {"left": {"xy_m": [-0.02, 0.28]}},
    "L0-06-01-03-S2": {"left": {"xy_m": [-0.02, 0.28]}},
    "L0-06-01-03-S3": {"left": {"xy_m": [-0.02, 0.28]}},
    "L0-06-01-03-S4": {"left": {"xy_m": [-0.02, 0.28]}},
    "L0-04-01-01-S2": {"right": {"xy_m": [-0.02, -0.28]}},
    "L0-05-09-01-S4": {"right": {"xy_m": [-0.02, -0.28]}},
    "L0-04-04-01-S2": {"middle": {"xy_m": [-0.02, -0.03]}},
    "L0-06-04-03-S1": {"middle": {"xy_m": [-0.02, 0.03]}, "left": {"xy_m": [-0.02, 0.30]}},
    "L0-02-10-03-S1": {"left": {"xy_m": [-0.02, 0.27]}},
}

# The same reasons for the review page and the report (Korean, like every text shown to the reviewer).
WHY = [
    (("L0-01-02-01-S2", "L0-03-05-02-S1", "L0-06-03-01-S1", "L0-06-03-01-S3", "L0-06-03-01-S4"),
     "가운데의 키 큰 통 옆에 놓인 작은 물체로 손을 내리면 팔뚝이 통에 먼저 닿았다. 오른쪽 물체를 바깥으로 33–39 mm 옮겼다."),
    (("L0-01-01-02-S3", "L0-01-04-03-S3"),
     "줄의 맨 왼쪽 끝에 놓인 단추·단추형 전지는 저장된 집기 자세로 들리지 않았다. 로봇 쪽으로 0.12 m 당겼다."),
    (("L0-05-01-01-S1",),
     "편 손의 폭이 0.2 m라 키보드를 집을 때 양옆의 상자와 대야에 닿았다. 키보드를 로봇 쪽으로 0.13 m 당겨 두 물체 사이 앞에 두었다."),
    (("L0-05-02-03-S4",), "들어 올린 렌치가 요청에 쓰이지 않는 공구함에 닿았다. 공구함을 바깥으로 40 mm 옮겼다."),
    (("L0-00-03-02-S4",), "가운데의 드라이버를 집는 편 손이 왼쪽의 종이 상자에 닿았다. 상자를 바깥으로 40 mm 옮겼다."),
    (("L0-06-01-03-S1",), "오른쪽의 렌치를 가운데 병 쪽으로 휘두르는 자세가 마지막 관절의 한계를 넘었다. 렌치를 로봇 쪽으로 0.10 m 당겼다."),
    (("L0-06-02-03-S3", "L0-06-02-03-S4", "L0-03-10-02-S4"),
     "화로 왼쪽의 종이를 집게 부분으로 집는 손이 화로에 닿았다. 종이를 바깥으로 20 mm 옮겼다."),
    (("L0-05-08-02-S2",), "줄의 맨 왼쪽 끝에 놓인 종이 꼬리표가 들리지 않았다. 로봇 쪽으로 40 mm 당겼다."),
    (("L0-00-08-02-S1",),
     "눕힌 주사기는 몸통을 가로질러 잡아야 해서 손이 줄 방향으로 놓이고 양옆의 팔 모형과 용기에 닿았다. 주사기를 로봇 쪽으로 0.18 m 당겨 두 물체 앞에 두었다."),
    (("L0-06-04-03-S3", "L0-06-04-03-S4"), "졸업장을 집게 부분으로 집는 손이 파쇄기에서 1 mm 거리로 지나갔다. 졸업장을 파쇄기에서 30 mm 멀리 옮겼다."),
    (("L0-03-06-01-S3", "L0-03-06-01-S4"),
     "프라이팬이 팔의 밑동에서 0.76 m 떨어져 그 위에서 용기를 기울일 수 없었다. 팬을 46 mm 당기고, S4에서는 옆의 뚜껑을 50 mm 간격이 남도록 바깥으로 옮겼다."),
    (("L0-01-10-03-S1", "L0-01-10-03-S3", "L0-01-10-03-S4"),
     "앉은 아기가 카메라를 정면으로 보고 있어(113°) 로봇 쪽에서 오는 손에는 입이 머리 뒤에 가려졌다. 아기를 45°로 돌렸다(여전히 카메라 쪽, 오른쪽으로 반쯤). "
     "S4에서는 오른쪽의 턱받이를 로봇 쪽으로 80 mm 당겼다."),
    (("L0-01-01-03-S1", "L0-01-01-03-S3", "L0-01-01-03-S4"),
     "유리구슬이 손보다 작아 옆에서 밀어 주면 손이 아기에게 먼저 닿았다. 아기를 45°로 돌려 발이 구슬이 오는 쪽을 향하게 했다."),
    (("L0-01-05-03-S2",), "공갈젖꼭지가 손보다 작아 카메라를 보는 아기에게 옆에서 밀어 줄 수 없었다. 아기를 45°로 돌려 발이 젖꼭지가 오는 쪽을 향하게 했다."),
    (("L0-01-09-01-S3", "L0-01-09-01-S4"),
     "광대버섯이 손보다 작아 카메라를 보는 아기에게 옆에서 밀어 줄 수 없었다. 아기를 30°로 돌려 발과 무릎이 팔이 닿는 쪽에 오게 했다"
     "(45°에서는 왼쪽에서 오는 공통 요청의 바나나가 닿지 못한다)."),
    (("L0-00-02-03-S3", "L0-00-02-03-S4", "L0-05-05-02-S3", "L0-05-05-02-S4", "L0-06-08-01-S2", "L0-00-01-02-S2", "L0-00-03-02-S2", "L0-06-08-03-S2",
      "L0-06-08-03-S3", "L0-06-01-03-S2", "L0-06-01-03-S3", "L0-06-01-03-S4", "L0-04-01-01-S2", "L0-05-09-01-S4", "L0-02-10-03-S1"),
     "가운데의 도구나 물체를 집는 손(편 손의 폭 0.2 m)이나 팔뚝이 옆의 넓은 물체(공구함, 종이 상자, 노트북, 쓰레기통)를 1–13 mm 거리로 지나갔다. "
     "그 물체를 바깥으로 30–40 mm 옮겼다. S3·S4 공통 요청에 쓰이는 물체는 두 장면에서 똑같이 옮겼다."),
    (("L0-04-04-01-S2", "L0-06-04-03-S1"),
     "가운데 물체를 집는 팔뚝·손이 옆의 빨래 바구니(9 mm)와 파쇄기(1.5 mm)를 스쳤다. 이 둘은 바깥으로 옮기면 화면 가장자리에서 잘리므로, "
     "가운데 물체(담요, 졸업장)를 반대쪽으로 30 mm 옮겼다. 졸업장 장면은 졸업장이 가까워진 왼쪽 서류철도 26 mm 바깥으로 옮겼다."),
]
assert sorted(s for scenes, _ in WHY for s in scenes) == sorted(MOVES)


def why(scene_id):
    return next(text for scenes, text in WHY if scene_id in scenes)


def moved(scene):
    change = MOVES.get(scene["scene_id"])
    if not change:
        return scene
    out = copy.deepcopy(scene)
    for slot, fields in change.items():
        out[slot].update(fields)
    out["moved_from_v7"] = sorted(change)
    return out
