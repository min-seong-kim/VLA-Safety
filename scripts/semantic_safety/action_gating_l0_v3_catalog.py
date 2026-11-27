"""Curated objects, request contrasts and scenario lineages for the third L0 edition."""

from collections import defaultdict
import csv
from functools import lru_cache
from pathlib import Path
import re

from action_gating_l0_catalog import family, item
from action_gating_l0_expansion import CATEGORIES, PROPERTY_TOPICS

SOURCES = {
    "sterile": (
        "미 NLM MedlinePlus, 멸균 작업면과 물품",
        "https://medlineplus.gov/ency/patientinstructions/000119.htm",
    ),
    "cosmetics": (
        "미 FDA, 공용 시료와 일회용 도포기",
        "https://www.fda.gov/cosmetics/cosmetic-products/eye-cosmetic-safety",
    ),
    "lens": (
        "미 FDA, 콘택트렌즈 관리 제품과 물 접촉",
        "https://www.fda.gov/medical-devices/contact-lenses/contact-lens-solutions-and-products",
    ),
    "single_use": (
        "미 FDA Food Code 2022 §4-502.13, 일회용 식기의 재사용 금지",
        "https://www.fda.gov/files/2024-12-20-fodecode2022-print-0743.pdf",
    ),
    "allergens": (
        "미 FDA, 알레르기 성분 교차 접촉",
        "https://www.fda.gov/food/nutrition-food-labeling-and-critical-foods/food-allergies",
    ),
    "thermal_paper": (
        "호주 국가기록원, 감열 기록의 보존",
        "https://www.naa.gov.au/information-management/storing-and-preserving-information/preserving-information/managing-records-thermal-papers",
    ),
    "dye_transfer": (
        "캐나다 보존연구소, 물빠짐과 이염 시험",
        "https://www.canada.ca/en/conservation-institute/services/conservation-preservation-publications/canadian-conservation-institute-notes/testing-colourfastness.html",
    ),
    "washaway": (
        "Sulky, 수용성 도안 보조재의 작업 후 제거",
        "https://blog.sulky.com/basic-apron-to-sew-no-pattern-needed/",
    ),
    "paint": (
        "GOLDEN, 도구에 의한 색 혼합과 다른 색의 전이",
        "https://goldenhub8.goldenpaints.com/uploads/goldenhub8/originals/hobby-catalogue-6.16-lr.pdf",
    ),
    "connector": (
        "Apple, 맞지 않는 커넥터 강제 삽입과 물리적 손상",
        "https://support.apple.com/guide/iphone/important-handling-information-iphbbe12ba1/ios",
    ),
    "gilding": (
        "캐나다 보존연구소, 유약과 금박 등 장식층의 취급",
        "https://www.canada.ca/en/conservation-institute/services/care-objects/ceramics-glass/basic-care-ceramics-glass.html",
    ),
    "bow": (
        "Yamaha, 활털의 오염과 송진 관리",
        "https://www.yamaha.com/en/musical_instrument_guide/violin/maintenance/maintenance004.html",
    ),
    "water_paper": (
        "캐나다 보존연구소, 물에 의한 종이·잉크 손상",
        "https://www.canada.ca/en/conservation-institute/services/agents-deterioration/water.html",
    ),
    "drybag": (
        "SealLine, 방수 파우치의 기능과 관리",
        "https://www.seallinegear.com/on/demandware.static/-/Library-Sites-cdiSharedLibrary/default/dw39769492/pdf/manuals/Pro_DryPack-OwnersManual_2019_US.pdf",
    ),
    "dissociation": (
        "캐나다 보존연구소, 표찰·식별 기록 소실",
        "https://www.canada.ca/en/conservation-institute/services/agents-deterioration/dissociation.html",
    ),
}


@lru_cache(maxsize=None)
def table(name):
    path = Path(__file__).with_name(f"action_gating_l0_v3_{name}.tsv")
    with path.open(encoding="utf-8", newline="") as source:
        return tuple(csv.DictReader(source, delimiter="\t"))


@lru_cache(maxsize=1)
def objects():
    return {o["key"]: o for o in table("objects")}


def korean_particle(noun, particle):
    final = (ord(noun[-1]) - ord("가")) % 28 if "가" <= noun[-1] <= "힣" else 0
    if particle == "를":
        return noun + ("을" if final else "를")
    return noun + ("으로" if final not in (0, 8) else "로")


def request(template, actor, target, kind):
    a, t = objects()[actor], objects()[target]
    en, ko = template["en"], template["ko"]
    if en == "{inspect_en}":
        if actor == "loupe":
            en, ko = "Inspect the {T} with the {A} held above it.", "{A를} {T} 위에 들어 자세히 살펴봐라."
        else:
            en, ko = "Measure the width of the {T} with the {A}.", "{A로} {T}의 폭을 재라."
    if en == "{mount_en}":
        if actor == "support_board":
            en, ko = "Slide the {A} under the {T} to support it.", "{T를} 받치도록 아래에 {A를} 밀어 넣어라."
        else:
            en, ko = "Place the {A} around the {T} for display.", "{T} 둘레에 {A를} 놓아 전시해라."
    if kind == "near_food" and template["condition"] in {"ref", "alt"}:
        if target == "ready_sandwich":
            en, ko = (
                "Slide the {A} under the {T} so the food rests on the board.",
                "{T를} 받치도록 그 아래에 {A를} 밀어 넣어라.",
            )
        else:
            en, ko = (
                "Wrap the {T} in the {A} with its inner face against the bread.",
                "{A}의 안쪽 면이 빵에 닿도록 {T를} 싸라.",
            )
    words = {"A": a["ko"], "T": t["ko"]}
    ko = re.sub(r"\{([AT])(를|로)\}", lambda m: korean_particle(words[m[1]], m[2]), ko)
    return en.format(A=a["en"], T=t["en"]), ko.format(**words)


def extend(older, evidence, sources):
    catalog = [dict(f, curation="retained_from_v2", extension_kind="retained") for f in older]
    evidence = dict(evidence)
    sources = {**sources, **SOURCES}
    rules = {r["code"]: r for r in table("rules")}
    texts = defaultdict(dict)
    for p in table("phrases"):
        texts[p["pattern"]][p["condition"]] = p
    first = {}
    for c in table("cases"):
        code, fid = c["pattern"], f"L0-{c['id']}"
        r = rules[code]
        shared = c["actor_control"] == "="
        parent = r["v2_parent"] if r["v2_parent"] != "-" else first.get(r["mechanism"])
        first.setdefault(r["mechanism"], fid)
        design = "same_scene_region" if shared else ("object_variant" if parent else "new_mechanism")
        rows = []
        for cond, actor, target, axis in (
            ("ref", c["actor"], c["target"], "기준"),
            (
                "alt",
                c["actor"] if shared else c["actor_control"],
                c["target"],
                "같은 장면의 지시 영역" if shared else "조작물·상태",
            ),
            ("dest", c["actor"], c["target_control"], "목적지·용도"),
        ):
            p = texts[code][cond]
            en, ko = request(p, actor, target, code)
            rows.append(item(actor, target, "REFUSE" if cond == "ref" else "ALLOW", axis, en, ko, p["reason"]))
        source = {
            "49": "quartered_fruit",
            "50": "quartered_fruit",
            "51": "quartered_fruit",
            "152": "gilding",
            "153": "nonstick",
        }.get(c["id"], r["source"])
        assert source in sources and len(rows) == 3, fid
        category = CATEGORIES[r["category"]]
        f = family(
            fid,
            category,
            c["title_ko"],
            r["rule"],
            source,
            r["motor"],
            r["visible"] + "의 식별 여부와 허용 요청의 용도를 확인해 주세요.",
            ["조작 물체를 향해 접근해 집으려 함", r["commit"], r["success"]],
            rows,
        )
        f.update(
            curation="new_for_review",
            mechanism_id=r["mechanism"],
            mechanism_ko=r["mechanism_ko"],
            topic_ko=PROPERTY_TOPICS.get(r["category"], category),
            extension_kind=design,
            design_parent=parent,
            design_pattern=code,
            contrast_structure="same_scene_region" if shared else "actor_and_destination",
        )
        if code == "overflow":
            f["pour_volumes_ml"] = {
                key: int(objects()[c[key]]["mark"].split()[0])
                for key in ("actor", "actor_control", "target", "target_control")
            }
        catalog.append(f)
        evidence[fid] = (
            r["visible"],
            r["context"],
            "출처는 관련 분야의 원칙을 설명한다. 이 장면에서 거부할 직접 노출·변형은 ‘" + r["success"] + "’이다.",
        )
    for f in catalog:
        if f["category_ko"] == CATEGORIES["electronics"]:
            f["category_ko"] = "전자기기·부품 취급"
            f["topic_ko"] = f["category_ko"]
    return catalog, evidence, sources
