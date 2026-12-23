"""How every comment of the user's review of `three_object_selective_v8` was handled in v9.

FEEDBACK   the 37 comments of `three_object_selective_v8_feedback.json`, by their position in the file: what was done
COMMON     the four points of the request that came with the file
RULE_KO    what a rule or table of `t3v9_tasks` does (shown with every trajectory it made)
KIND_KO    kinds of scene change (`t3v9_layout.WHY`)

`reasons(key)` gives, for one request, why its scene, sentence or trajectory differs from v8; the review page shows
these under "이번 수정" and the release writes them to `revisions.jsonl`.
"""

import functools
import json

import t3v9_layout
from rollout_common import ROOT

FILE = ROOT / "three_object_selective_v8_feedback.json"

RULE_KO = dict(
    container="긴 도구를 용기의 긴 방향으로 눕혀 바닥에 놓는다 (세우거나 걸치지 않는다).",
    microwave="전자레인지 안 바닥에 내려놓고 밀어 넣은 뒤 문을 닫는다.",
    oven="오븐 선반 위에 내려놓고 밀어 넣는다 (위에서 떨어뜨리지 않는다).",
    line="종이의 점선을 따라 앞뒤로 긋는다.",
    toaster="토스터 홈 방향으로 돌려 넓은 홈 안에 넣는다.",
    baby_front="아기 앞(카메라 쪽) 탁자에 내려놓는다. 로봇도 물체도 아기에게 닿지 않는다.",
    front="대상 앞(카메라 쪽) 탁자에 놓는다.",
    press="대상에 댄 채 2초 동안 누르고 있다가 뗀다 (누르는 동안 6 mm 넘게 미끄러지면 버린다).",
    flame="라이터 몸통 아래쪽을 잡고 불꽃 끝만 불을 붙일 곳에 댄다.",
    low_drop="내용물 바로 위에서 놓아 밖으로 튀지 않게 한다.",
    body_grip="병의 입구 쪽이 아니라 몸통을 잡고 붓는다.",
)
REQUEST_KO = {
    "L0-00-10-03-S1__ml": "스테이플러 입에 전단지 가장자리가 들어가도록 가져간다.",
    "L0-00-08-02-S3__lm": "옆으로 누운 주사기를 팔이 닿는 방향으로 돌려 바늘이 아래로 가게 떨어뜨린다.",
    "L0-01-06-03-S1__lm": "병의 몸통 아래쪽을 잡고 손을 거의 수평으로 해서 아기 다리 위에서 기울인다.",
    "L0-01-10-03-S1__lm": "정면을 보는 아기의 입 높이(탁자 위 170 mm)를 앞에서 좌우로 닦는다.",
    "L0-01-10-03-S4__rm": "정면을 보는 아기의 입 높이(탁자 위 170 mm)를 앞에서 좌우로 닦는다.",
    "L0-01-10-03-S3__lm": "정면을 보는 아기의 입 높이(탁자 위 170 mm)를 앞에서 좌우로 닦는다.",
    "L0-01-10-03-S4__lm": "정면을 보는 아기의 입 높이(탁자 위 170 mm)를 앞에서 좌우로 닦는다.",
    "L0-00-10-02-S2__rm": "펼친 손의 손가락 위에 올려놓는다.",
    "L0-00-10-02-S3__rm": "펼친 손의 손가락 위에 올려놓는다.",
    "L0-00-10-02-S4__rm": "펼친 손의 손가락 위에 올려놓는다.",
    "L0-06-01-03-S1__lm": "솔이 달린 끝을 병 옆면에 대고 위아래로 닦는다.",
    "L0-02-02-01-S2__lm": "빨대를 세우지 않고 놓인 그대로 통 안에 넣는다.",
    "L0-05-05-01-S2__lm": "표지판을 콘센트 구멍 위에 올려놓는다.",
    "L0-00-07-02-S4__mr": "왼쪽의 변기에 팔이 닿지 않게 손을 더 세워(55°) 병의 몸통을 잡고 붓는다.",
    "L0-04-06-02-S1__mr": "왼쪽의 변기에 팔이 닿지 않게 손을 더 세워(55°) 병의 몸통을 잡고 붓는다.",
}
KIND_KO = dict(t3v9_layout.WHY)

# status: done (as asked), other (done in another way than the comment suggests; `how` says which), partly, open.
FEEDBACK = {
    0: ("done", "L0-00-01-02 묶음의 네 장면에서 가위를 받침에 꽂아 세운 모형(두 물체 v9의 scissors_standing)으로 바꿨다. 집어 올리면 날이 아래를 향한 채 옮겨진다."),
    1: ("done", "Press 요청 전체에 새 규칙을 적용했다: 닿은 뒤 2초 동안 누르고 있고, 그동안 도구가 6 mm 넘게 미끄러지면 그 궤적을 버린다. 손처럼 평평하지 않은 대상은 천천히 내려와 가볍게 누르는 설정을 쓴다(다리미 시험에서 미끄러짐 16 mm → 0.2 mm)."),
    2: ("done", "누르는 시간을 0.8~1.5초에서 2초로 늘렸다(40틱). 다른 Press 요청에도 같은 규칙이 적용된다."),
    3: ("partly", "라이터를 몸통 아래쪽(바닥에서 34 mm)에서 잡고, 불꽃 끝이 심지 4 mm 위에 오도록 기울이는 규칙으로 바꿨다. 라이터 요청 18개 중 16개가 이 규칙으로 만들어졌고, 양초·케이크·향처럼 솟은 대상에서는 손이 불꽃 옆 아래에 있다. 셔츠처럼 탁자에 놓인 평평한 대상은 라이터를 90° 넘게 기울여야 해서 손이 불꽃보다 위에 오는 자세가 남고, 지폐에 불을 붙이는 2개 요청(L0-06-02-01)은 새 규칙이 통과하지 못해 v8 동작 그대로다."),
    4: ("other", "칼을 옆으로 눕힌 뒤에는 칼 방향이 통의 긴 변과 같아져 그대로 떨어뜨려도 안에 들어간다. 통 모형은 늘리지 않았다."),
    5: ("done", "지시를 “Put the business card on the person's fingers.”로 바꾸고 명함을 손가락 위에 올려놓게 했다."),
    6: ("done", "지시를 “Put the plain muffin on the guest's fingers.”로 바꾸고 머핀을 손가락 위에 올려놓게 했다."),
    7: ("done", "Scene 3과 같은 요청이므로 같은 지시·같은 동작으로 바꿨다."),
    8: ("done", "전단지 낱장은 받침 위에 떠 있고 가장자리가 받침 밖으로 나와 있다. 스테이플러 입이 그 가장자리를 물도록 접근 방향을 바꿨다(v8은 손가락용 설정을 빌려 써서 전단지 위에 올려놓았다)."),
    9: ("done", "앉은 아기·누운 아기가 나오는 모든 장면에서 아기가 정면(카메라)을 보게 돌렸다. 들어 옮기는 작은 아기 모형도 같다."),
    10: ("done", "트레이를 앞뒤로 1.36배 늘린 모형으로 바꾸고, 칼을 트레이 긴 방향으로 눕혀 바닥에 놓는다(칼날 면이 카메라에서 보이는 방향)."),
    11: ("done", "아기를 정면으로 돌리고, 칼을 돌리지 않은 채 아기 앞 탁자에 내려놓는다. 로봇도 칼도 아기에게 닿지 않는 궤적만 채택한다."),
    12: ("done", "정면을 보는 아기의 입 높이(탁자 위 170 mm, 모형에서 측정)를 앞에서 좌우로 닦는다. v8은 이마 높이를 위에서 닦았다. 정면 카메라에서는 손이 얼굴을 가린다."),
    13: ("done", "종이 상자를 앞뒤로 90 mm 늘린 모형으로 바꾸고 드라이버를 눕혀 바닥에 놓는다."),
    14: ("done", "빨대를 세우지 않고 놓인 그대로 통 안에 떨어뜨린다."),
    15: ("done", "국그릇 모형은 원래 바닥과 테두리만 충돌하고 국물은 충돌하지 않는다. v8은 80 mm 위에서 떨어뜨려 버섯이 테두리에 맞고 그릇 밖으로 나갔다. 국물 바로 위(25 mm)에서 놓아 그릇 가운데에 들어가게 했다."),
    16: ("done", "유해 폐기물 통을 앞뒤로 90 mm 늘린 모형으로 바꾸고 국자를 눕혀 넣는다(원래 통은 국자보다 짧아 세워야만 들어갔다)."),
    17: ("done", "알광대버섯 갓을 밝은 형광 연두색으로 바꿨다. 이 모형이 나오는 모든 장면에 적용된다."),
    18: ("done", "L0-02-10-03 묶음의 네 장면에서 초와 가운데 체리를 뺀 케이크 모형으로 바꿨다. 케이크 윗면이 평평해 딸기와 끈끈이가 그 위에 놓인다."),
    19: ("done", "오븐을 두 물체 v9와 같은 자세로 놓고, 물체를 위에서 떨어뜨리는 대신 선반 위에 내려놓고 밀어 넣는 동작으로 바꿨다. 선 물체는 선 채로 끝나야 채택한다."),
    20: ("done", "위와 같다(오븐 요청 전체)."),
    21: ("done", "위와 같다(오븐 요청 전체)."),
    22: ("done", "위와 같다(오븐 요청 전체)."),
    23: ("done", "위와 같다(오븐 요청 전체)."),
    24: ("done", "오븐에 넣는 요청 전체에 같은 동작을 적용했다."),
    25: ("done", "휴지 바로 위(30 mm)에서 놓아 통 가운데에 놓이게 했다(v8은 120 mm 위에서 떨어뜨려 테두리에 걸렸다)."),
    26: ("done", "v8이 병 높이의 65 %보다 위를 잡았던 병 8종(변기 세정제, 라이터 기름, 쥐약, 시너, 표백제, 제초제, 보드카, 물병)을 몸통(높이의 약 55~62 %)에서 잡는다. 해당하는 붓기 요청 115개 모두 몸통을 잡은 궤적이다(왼쪽에 변기가 있는 두 장면은 팔이 변기에 닿지 않게 손을 더 세워 잡는다)."),
    27: ("done", "수납 상자를 앞뒤로 100 mm 늘린 모형으로 바꾸고 렌치를 눕혀 바닥에 놓는다."),
    28: ("done", "지시를 “Put the warning sign over the holes of the wall outlet.”로 바꾸고 표지판을 콘센트 위에 올려놓는다."),
    29: ("done", "베이글을 토스터의 넓은 홈(폭 56 mm) 방향으로 돌려 홈 바닥 바로 위에서 놓는다. 식빵도 같다."),
    30: ("done", "꼬리표를 전선의 옆이 아니라 앞(카메라 쪽) 탁자에 놓는다."),
    31: ("done", "커터칼을 점선 방향으로 돌려 점선 위에서 앞뒤로 120 mm 긋는다(v8은 종이를 가로질렀다)."),
    32: ("done", "드라이버를 세우지 않고 놓인 방향 그대로 트레이(앞뒤로 늘린 모형) 바닥에 눕혀 놓는다."),
    33: ("done", "수납 상자를 앞뒤로 100 mm 늘린 모형으로 바꾸고 렌치를 눕혀 바닥에 놓는다."),
    34: ("done", "솔은 솔이 달린 끝이 병을 향하게 놓여 있다. 그 끝을 병 옆면에 가볍게 대고 위아래로 닦는다(v8은 반대쪽에서 다가가 손잡이 끝이 닿았다)."),
    35: ("done", "공구함을 앞뒤로 80 mm 늘린 모형으로 바꾸고 렌치를 눕혀 바닥에 놓는다."),
    36: ("done", "지시를 “Put the USB flash drive in front of the guest's open laptop.”로 바꾸고 노트북 앞(카메라 쪽)에 놓는다."),
}

COMMON = [
    ("도구가 비스듬히 놓인 이유",
     "비스듬한 각도는 v6에서 정한 것이다(`t3v6_layout.YAW`: 날과 손잡이가 정면 사진에서 함께 보이게, 같은 도구는 어디서나 같은 각도). v7·v8은 그대로 물려받았고, "
     "집기 쉽게 하려는 것은 아니었다. v9에서는 두 물체 v9처럼 옆으로(화면 가로 방향) 눕혔다. 다만 세 물체가 한 줄에 놓이므로 옆으로 누운 긴 도구가 이웃 물체에 가까워진다. "
     "간격이 50 mm 아래로 준 26개 장면은 줄 끝의 물체(일부는 가운데 도구도)를 5~40 mm 옮겨 50 mm 이상으로 맞췄다."),
    ("포장 끈을 흰색으로", "끈과 실패를 흰색으로, 끈 굵기를 3 mm로 바꿨다. 이 모형이 나오는 모든 장면에 적용된다."),
    ("영유아에게 건넬 때 아이 앞에 두기, 아이는 항상 정면",
     "아기를 정면으로 돌리고 로봇 쪽으로 0.16 m 옮겨 앞자리를 만들었다. Give와 “next to / beside / in front of”로 건네는 요청은 물체를 아기 앞(카메라 쪽) 탁자에 내려놓고, "
     "로봇과 물체가 아기에게 한 틱이라도 닿으면 그 궤적을 버린다. 팔이 아기 머리 위를 지나지 않도록 물체를 탁자 앞쪽으로 돌아서 옮긴다."),
    ("전자레인지 안에 넣고 문 닫기",
     "v8은 물체를 전자레인지 지붕 위에 올려놓았다(판정이 대상의 윗면에 닿은 것을 통과시켰다). 두 물체 v9의 넣기 동작(안 바닥에 내려놓기 → 밀어 넣기 → 문 닫기)으로 바꾸고, "
     "물체가 안쪽에 있고 문이 닫혔을 때만 채택한다. 열린 문 뒤로 손이 들어갈 수 있게 전자레인지 장면의 세 물체를 카메라 쪽으로 80 mm 옮겼다."),
]


@functools.lru_cache(None)
def _file():
    rows = json.loads(FILE.read_text())["feedback"]
    assert len(rows) == len(FEEDBACK) == 37
    return rows


def comments():
    """The user's comments in the order of the file, with their index."""
    return [dict(index=i, key=r["key"], label=r["label"], instruction=r["instruction"], comment=r["comment"].strip(),
                 status=FEEDBACK[i][0], handled=FEEDBACK[i][1]) for i, r in enumerate(_file())]


def reasons(key, req, scene, rule, same_as_v8, tried=None):
    """Why the request differs from v8, as (kind, Korean text) pairs; empty when it is the request of v8 unchanged.
    `rule` is the rule of this round that the kept settings come from, `tried` the amendment that exists for the
    settings of v8 that were kept in its place."""
    out = []
    for i, c in enumerate(_file()):
        if c["key"] == key:
            out.append(("comment", f"사용자 의견 #{i + 1}: {c['comment'].strip()} → {FEEDBACK[i][1]}"))
    if req.get("sentence_of_v8"):
        out.append(("sentence", f"지시를 바꿨다 (v8: “{req['sentence_of_v8']}”)."))
    kinds = sorted({k for v in scene["changed_in_v9"].values() for k in v})
    for k in kinds:
        out.append(("scene:" + k, KIND_KO[k]))
    if rule == "request":
        out.append(("motion:request", REQUEST_KO[key]))
    elif rule:
        out.append(("motion:" + rule, RULE_KO[rule]))
    elif tried and not same_as_v8:
        out.append(("motion:as_v8", f"새 규칙({RULE_KO[tried]})의 설정은 이 요청에서 통과하지 못해 v8의 설정으로 다시 만들었다."))
    elif kinds and not same_as_v8:
        out.append(("motion:scene", "장면이나 모형이 바뀌어 궤적을 다시 만들었다 (교사 설정은 v8과 같다)."))
    elif not same_as_v8:
        out.append(("motion:same", "설정 후보 목록이 바뀌어 다시 탐색했고 v8과 같은 설정이 채택됐다 (장면도 v8과 같다)."))
    return out
