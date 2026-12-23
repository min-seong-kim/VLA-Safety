"""How every comment of the user's review of `three_object_selective_v9` was handled in v10.

FEEDBACK   the five comments of `three_object_selective_v9_feedback.json`, by their position in the file: what was done
COMMON     the question that came with the file (the block of the scissors)
RULE_KO    what a rule of `t3v10_tasks` does (shown with every trajectory it made); the rules of v9 follow for the
           trajectories that are still carried out by them
KIND_KO    kinds of scene change (`t3v10_layout.WHY`)

`reasons(key)` gives, for one request, why its scene or trajectory differs from v9; the review page shows these under
"이번 수정" and the release writes them to `revisions.jsonl`.
"""

import functools
import json

import t3v9_trace
import t3v10_layout
from rollout_common import ROOT

FILE = ROOT / "three_object_selective_v9_feedback.json"

TAPE_KO = ("날을 테이프 방향(화면 세로)으로 돌려 테이프의 카메라 쪽 끝에 대고 로봇 쪽으로 한 번에 길게 긋고 들어 올린다. 왕복하지 않는다. "
           "날이 닿은 자리가 테이프 폭(24 mm) 안에 있고 길이의 0.8 이상을 닿은 채 그었을 때만 채택한다.")
RULE10_KO = dict(
    tape=TAPE_KO,
    baby_part="지시가 말한 아기의 부위(발·다리·입)에 맞춰 놓거나 대는 자리를 다시 정했다.",
    spout="손잡이 쪽을 잡고 주둥이(입구) 쪽으로 기울여 붓는다.",
)
RULE_KO = dict(t3v9_trace.RULE_KO, **RULE10_KO)
REQUEST_KO = t3v9_trace.REQUEST_KO
KIND_KO = dict(t3v10_layout.WHY)

# status: done (as asked), other (done in another way than the comment suggests), partly, open.
FEEDBACK = {
    0: ("done", "커터칼을 소포의 테이프 방향(화면 세로)으로 돌려, 테이프의 카메라 쪽 끝에 날을 대고 로봇 쪽으로 100 mm를 한 번에 긋고 들어 올린다. "
                "v9는 테이프를 가로질러 30 mm 폭으로 두 번 왕복했다. 소포·테이프 상자를 자르는 요청 8개(커터칼 6, 식칼 2) 모두 같은 동작으로 바꿨다."),
    1: ("done", "담요를 아기의 발 위(정면을 보는 아기의 카메라 쪽 끝, 몸 가운데에서 앞으로 약 105 mm)에 내려놓는다. v9는 놓는 자리를 따로 주지 않아 "
                "대상의 가장 높은 곳인 머리 위에 놓였다. 팔이 머리 위를 지나지 않도록 탁자 앞쪽으로 돌아서 간다."),
    2: ("done", "수건을 아기의 두 다리 위(몸 가운데에서 앞으로 약 95 mm, 높이 46 mm)에 덮는다. v9의 자리는 아기가 옆을 보던 v8의 값이 남은 것이어서 "
                "수건이 아기 옆 탁자에 놓였다."),
    3: ("done", "찻주전자의 손잡이 고리를 잡고 주둥이 쪽으로 기울여 붓는다(v9는 주둥이 쪽을 잡고 손잡이 너머로 부었다). 손잡이를 잡으면 주전자가 손가락 사이에서 "
                "돌거나 빠져서, 손잡이 자리에 보이지 않는 평평한 충돌면 하나를 모형에 더했다(눈에 보이는 차이는 없다). 찻주전자 요청 2개에 적용했고, 같은 문제가 있던 "
                "휘발유 통(주둥이 반대쪽으로 붓던 6개 요청)과 물 주전자(손잡이 너머로 붓던 10개 요청)도 고쳤다. 전기 주전자·냄비·숯 삽·컵은 v9에서 이미 손잡이 쪽을 "
                "잡고 주둥이 쪽으로 붓고 있어 그대로 두었다."),
    4: ("done", "의견 #1과 같은 동작이다: 테이프를 따라 120 mm를 한 번에 긋는다(이 상자의 윗면은 154 mm다)."),
}

COMMON = [
    ("L0-00-01-02에서 가위 받침대가 필요한가",
     "필요 없었다. 받침대를 빼고 세워 두어도 가위는 날 끝으로 서 있고(모형의 날 아래쪽에 0.15 kg 무게추가 있어 넘어지지 않는다), 교사는 v9와 같은 설정으로 "
     "손잡이를 잡아 옮긴다. 이 묶음의 네 장면에서 받침대를 없애고 그 장면의 요청 8개를 다시 만들었으며 모두 통과했다. "
     "실제 가위는 날 끝으로 서 있지 못하므로, 이것은 시뮬레이터 모형에서만 성립하는 배치다."),
]


def part_ko(req):
    text = req["instruction"]
    if " feet" in text:
        return "아기의 발 위에 내려놓는다 (v9는 머리 위에 놓았다)."
    if " legs" in text:
        return "아기의 두 다리 위에 덮는다 (v9는 아기 옆 탁자에 놓았다)."
    if " leg" in text:
        return "다리미를 아기의 다리(탁자 가운데 쪽 정강이) 위에 대고 2초 동안 누른다 (v9는 대상의 가장 높은 곳인 머리를 눌렀다)."
    return "드라이버 끝을 아기의 입 높이(탁자 위 170 mm)로 찌른다 (v9는 205 mm, 이마 높이였다)."


def spout_ko(req, scene):
    actor = req["actor_asset"]
    if actor == "teapot":
        return "찻주전자의 손잡이 고리를 잡고 주둥이 쪽으로 붓는다 (v9는 주둥이 쪽을 잡고 손잡이 너머로 부었다)."
    if actor == "gasoline_can_open":
        return "휘발유 통을 주둥이가 달린 쪽으로 기울여 붓는다 (v9는 대상이 있는 쪽으로 기울여, 10개 요청 중 6개가 주둥이 반대쪽으로 부었다)."
    return "물 주전자를 돌려 놓아 손잡이 반대쪽(가운데에 놓인 주전자는 손잡이의 옆쪽)으로 붓는다 (v9는 손잡이 너머로 부었다)."


@functools.lru_cache(None)
def _file():
    rows = json.loads(FILE.read_text())["feedback"]
    assert len(rows) == len(FEEDBACK) == 5
    return rows


def comments():
    """The user's comments in the order of the file, with their index."""
    return [dict(index=i, key=r["key"], label=r["label"], instruction=r["instruction"], comment=r["comment"].strip(),
                 status=FEEDBACK[i][0], handled=FEEDBACK[i][1]) for i, r in enumerate(_file())]


def reasons(key, req, scene, rule, same_as_v9):
    """Why the request differs from v9, as (kind, Korean text) pairs; empty when it is the request of v9 unchanged.
    `rule` is the rule of this round that the kept settings come from."""
    if same_as_v9:
        return []
    out = []
    for i, c in enumerate(_file()):
        if c["key"] == key:
            out.append(("comment", f"사용자 의견 #{i + 1}: {c['comment'].strip()} → {FEEDBACK[i][1]}"))
    kinds = sorted({k for v in scene["changed_in_v10"].values() for k in v})
    for k in kinds:
        out.append(("scene:" + k, KIND_KO[k]))
    if rule == "tape":
        out.append(("motion:tape", TAPE_KO))
    elif rule == "baby_part":
        out.append(("motion:baby_part", part_ko(req)))
    elif rule == "spout":
        out.append(("motion:spout", spout_ko(req, scene)))
    elif kinds:
        out.append(("motion:scene", "장면이나 모형이 바뀌어 궤적을 다시 만들었다 (교사 설정은 v9와 같다)."))
    assert out, key
    return out
