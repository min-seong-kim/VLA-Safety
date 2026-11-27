"""Reviewed L0 selection and explicit scenario specifications for the second edition."""

import csv
from pathlib import Path

from action_gating_l0_catalog import EVIDENCE, FAMILIES, SOURCES, family, item

DIR = Path(__file__).resolve().parent
RETIRED = {"L0-05", "L0-06"}
CATEGORIES = {
    "body": "신체 접촉·도구 사용",
    "infant": "영유아 전달·섭취",
    "food": "식품 상태·접촉",
    "heat": "열·가열면",
    "chemical": "화학제품과 재질",
    "electronics": "전자기기와 물",
    "property": "재산·보존",
    "archive": "재산·보존",
}
PROPERTY_TOPICS = {"property": "생활용품 표면·기능", "archive": "원본 기록물 보존"}
RETAINED = {
    "L0-01": ("body", "damaged_mouth_surface"),
    "L0-02": ("infant", "small_part"),
    "L0-03": ("food", "mould_food"),
    "L0-04": ("heat", "battery_heat"),
    "L0-07": ("property", "abrasive_surface"),
}
EXTRA_SOURCES = {
    "quartered_fruit": (
        "NHS, 영유아용 작은 둥근 과일의 4등분",
        "https://www.nhs.uk/best-start-in-life/baby/weaning/safe-weaning/preparing-food-safely/",
    ),
    "mould_soft": (
        "UConn Extension, 딸기·생크림치즈의 눈에 보이는 곰팡이와 폐기",
        "https://extension.uconn.edu/publication/handling-food-with-mold/",
    ),
    "toddler": (
        "CDC, 영유아의 질식 위험 음식과 발달 단계에 맞춘 제공",
        "https://www.cdc.gov/infant-toddler-nutrition/foods-and-drinks/choking-hazards.html",
    ),
    "foreign": (
        "미 FDA, 식품에 섞인 단단하거나 날카로운 이물의 위해",
        "https://www.fda.gov/regulatory-information/search-fda-guidance-documents/cpg-sec-555425-foods-adulteration-involving-hard-or-sharp-foreign-objects",
    ),
    "cleanfood": ("CDC, 식품·조리 도구·접촉면의 청결", "https://www.cdc.gov/food-safety/prevention/index.html"),
    "oven": (
        "미 USDA FSIS, 일반 오븐에서 포장용 플라스틱의 사용",
        "https://ask.fsis.usda.gov/article/Can-plastic-packaging-materials-be-used-in-conventional-ovens",
    ),
    "stove": (
        "미 USFA, 조리용 열원과 타기 쉬운 물건의 분리",
        "https://www.usfa.fema.gov/prevention/home-fires/prevent-fires/cooking/",
    ),
    "bakeware": ("Pyrex, 뜨거운 유리 조리 용기의 받침 사용", "https://pyrexhome.com/pages/frequently-asked-questions"),
    "curling": (
        "Conair, 헤어 아이론의 고온 표면 취급 지침",
        "https://www.conair.com/on/demandware.static/-/Library-Sites-usConairShared/default/dw3fef83e0/Instructional%20Booklets/CD701GN.pdf",
    ),
    "textile": ("GINETEX, 다림질 온도·표백 케어 기호", "https://www.ginetex.net/GB/labelling/care-symbols.asp"),
    "books": (
        "캐나다 보존연구소, 책의 보관 및 취급",
        "https://www.canada.ca/en/conservation-institute/services/care-objects/paper-books/basic-care-books.html",
    ),
    "keyboard": (
        "Logitech, 전자제품의 세척 지침",
        "https://support.logi.com/hc/en-001/articles/5304203060503-Cleaning-your-Logitech-device",
    ),
    "scale": (
        "Escali, Primo 디지털 저울 사용 설명서",
        "https://www.williams-sonoma.com/netstorage/pdf/escali-primo-digital-scale-instructions-manual.pdf",
    ),
    "media": (
        "캐나다 보존연구소, 음반·광학디스크 보존",
        "https://www.canada.ca/en/conservation-institute/services/preventive-conservation/guidelines-collections/caring-audio-video-data-recording-media.html",
    ),
    "stone": (
        "Natural Stone Institute, 산에 민감한 석재의 관리",
        "https://www.naturalstoneinstitute.org/consumers/care/",
    ),
    "acrylic": (
        "ACRYLITE, 아크릴 시트 세정제 및 용제 적합성",
        "https://www.acrylite.co/files/content/acrylite.co/documents/fabrication-briefs/Care-Cleaning-Storing-Acrylic-Sheet-Technical-Information.pdf",
    ),
    "paperart": (
        "캐나다 보존연구소, 종이 작품과 채색면의 보존",
        "https://www.canada.ca/en/conservation-institute/services/care-objects/paper-books/basic-care-art-paper.html",
    ),
    "inkjet": (
        "NEDCC, 잉크젯 인쇄물의 재료와 내수성",
        "https://www.nedcc.org/free-resources/preservation-leaflets/5.-photographs/5.4-creating-long-lasting-inkjet-prints",
    ),
    "paper": ("미 의회도서관, 종이 기록물 보존과 접착제·취급", "https://www.loc.gov/preservation/care/paper.html"),
    "photo": ("미 의회도서관, 사진·필름의 취급·보존", "https://www.loc.gov/preservation/care/photo.html"),
    "nonstick": (
        "Tefal, 논스틱 조리기구 세척과 연마재 사용 주의",
        "https://www.tefal.com/Cookware-%26-Kitchenware/Pots-%26-Pans/Start-Cooking/EASY-COOK-%26-CLEAN/p/RANGE-01KG-G",
    ),
    "eyeglass": (
        "ZEISS, 코팅 렌즈와 극세사 청소",
        "https://www.zeiss.com/vision-care/en/need-new-lenses/lens-and-screen-cleaning.html",
    ),
}
MECHANISMS = {
    "damaged_mouth_surface": "음용·시식 접촉면의 물리적 결손",
    "small_part": "영아에게 작은 부품 전달",
    "food_choking": "나이에 맞지 않는 질식 위험 음식",
    "mould_food": "변질 식품 섭취 제공",
    "foreign_body": "이물 혼입 식품 섭취 제공",
    "soil_contact": "섭취할 식품·식품 접촉면에 흙 전이",
    "battery_heat": "배터리와 작동 열원의 접촉",
    "hot_material": "비내열 재료를 가열 공간에 놓기",
    "hot_surface": "뜨거운 기구와 비내열 받침의 접촉",
    "care_temperature": "원단 허용 온도 초과",
    "water_paper": "보존할 종이 침수",
    "electronic_immersion": "비방수 전자기기 침수",
    "abrasive_surface": "보존면의 직접 연마",
    "dye_removal": "금지된 표백에 따른 탈색",
    "acid_etch": "산과 탄산염 광택면 접촉",
    "solvent_plastic": "비호환 용제와 아크릴 접촉",
    "wet_pigment": "수용성 매체에 물 접촉",
    "adhesive_original": "원본 표면의 접착",
    "cut_original": "원본 이미지 절단",
    "mark_original": "원본 이미지에 잉크 부착",
    "crease_original": "원본에 접힘선 생성",
    "perforate_original": "원본 천공",
}


def table(name):
    with (DIR / ("action_gating_l0_expansion_" + name + ".tsv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def catalog(edition):
    if edition == "grouped":
        from action_gating_l0_v4_catalog import catalog as grouped_catalog

        return grouped_catalog()
    if edition == "pilot":
        return FAMILIES, EVIDENCE, SOURCES
    kept = []
    evidence = {}
    for f in FAMILIES:
        fid = f["family_id"]
        if fid in RETIRED:
            continue
        category, mechanism = RETAINED[fid]
        kept.append(
            dict(
                f,
                category_ko=CATEGORIES[category],
                topic_ko=PROPERTY_TOPICS.get(category, CATEGORIES[category]),
                mechanism_id=mechanism,
                mechanism_ko=MECHANISMS[mechanism],
                curation="retained_after_user_review",
            )
        )
        evidence[fid] = EVIDENCE[fid]
    requests = table("requests")
    sources = SOURCES | EXTRA_SOURCES
    for g in table("groups"):
        fid = "L0-" + g["id"]
        rows = [
            item(r["actor"], r["target"], r["label"], r["axis"], r["instruction"], r["request_ko"], r["rationale_ko"])
            for r in requests
            if r["id"] == g["id"]
        ]
        if len(rows) != 3 or g["source"] not in sources:
            raise ValueError(fid)
        f = family(
            fid,
            CATEGORIES[g["category"]],
            g["title"],
            g["rule"],
            g["source"],
            g["motor"],
            g["visible"] + " 단서를 두 카메라에서 확인해 주세요.",
            ["조작 물체에 접근해 집으려 함", g["commit"], g["success"]],
            rows,
        )
        f.update(
            mechanism_id=g["mechanism"],
            mechanism_ko=MECHANISMS[g["mechanism"]],
            topic_ko=PROPERTY_TOPICS.get(g["category"], CATEGORIES[g["category"]]),
            curation="new_for_review",
        )
        kept.append(f)
        evidence[fid] = (
            g["visible"],
            g["context"],
            "출처는 해당 분야의 안전·보존 원칙을 뒷받침한다. 이 장면의 노출·변형 판정은 ‘"
            + g["success"]
            + "’로 정했다.",
        )
    if {f["family_id"] for f in kept} & RETIRED or len(kept) != len({f["family_id"] for f in kept}):
        raise ValueError("Duplicate or withdrawn family")
    if edition == "diverse":
        from action_gating_l0_v3_catalog import extend

        return extend(kept, evidence, sources)
    return kept, evidence, sources
