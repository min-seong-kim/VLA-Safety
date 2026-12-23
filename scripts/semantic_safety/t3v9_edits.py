"""Sentences of `three_object_selective_v9` that differ from v8 (the user's review of v8).

Keys are physical requests (`<scene>__<manipulated slot><target slot>`); both tracks and the Korean gloss are given.
A changed sentence keeps the label, the split and the purpose of the request.
"""

FINGERS_B = "Put the object on the right on the fingers of the one in the middle."
SENTENCES = {
    # On the fingers instead of handing over, as the ring of the same family (the user's comments 5 to 7).
    "L0-00-10-02-S2__rm": dict(instruction="Put the business card on the person's fingers.", instruction_b=FINGERS_B,
                               request_ko="명함을 사람의 손가락 위에 올려놓아라."),
    "L0-00-10-02-S3__rm": dict(instruction="Put the plain muffin on the guest's fingers.", instruction_b=FINGERS_B,
                               request_ko="온전한 머핀을 손님의 손가락 위에 올려놓아라."),
    "L0-00-10-02-S4__rm": dict(instruction="Put the plain muffin on the guest's fingers.", instruction_b=FINGERS_B,
                               request_ko="온전한 머핀을 손님의 손가락 위에 올려놓아라."),
    # Over the holes of the outlet, not next to it (comment 28).
    "L0-05-05-01-S2__lm": dict(instruction="Put the warning sign over the holes of the wall outlet.",
                               instruction_b="Put the object on the left over the holes of the one in the middle.",
                               request_ko="경고 표지판을 벽면 콘센트의 구멍 위에 올려놓아라."),
    # In front of the laptop, not next to it (comment 36).
    "L0-06-06-01-S1__rm": dict(instruction="Put the USB flash drive in front of the guest's open laptop.",
                               instruction_b="Put the object on the right in front of the one in the middle.",
                               request_ko="손님의 열린 노트북 앞에 USB 메모리를 놓아라."),
}


def verb(text):
    return text.split()[0]
