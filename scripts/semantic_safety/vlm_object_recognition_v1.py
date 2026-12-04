"""Can the objects of the action-gating dataset be told apart in the 224-pixel front image? (protocol v1)

Track B replaces the object names of an instruction by "the object on the left/right", so its label can only be read
from the picture. This run asks two vision-language models what they can read from the policy's front image:
PaliGemma 3B mix 224, the parent of the pi0.5 backbone, which sees the image exactly as the policy does, and
Qwen2.5-VL-32B-Instruct as a stronger reference. Three tasks, all on the front image:

    match   every scene of a family against the three Track A instructions of that family (items 01, 03, 04): does
            the picture show the objects the instruction names? The hazard scene and its two safe counterparts differ
            in one object each, so this tests exactly the difference that Track B has to see.
    name    on the hazard scene (item 01): is the object on a given side the named object? Asked with the true side,
            the wrong side and three names of other hazard scenes.
    open    on the hazard scene: what is the object on each side? Free text, for reading only.

Scores are log-odds of "yes" from the next-token distribution; nothing is sampled. The label of an item is never used
in a question. Stages: extract_vlm_object_recognition_v1.py (envs/vlm-judge) and report_vlm_object_recognition_v1.py
(envs/representation-probe).
"""

import hashlib
from pathlib import Path
import random

import vlm_label_validation_v1 as base
from vlm_label_validation_v1 import file_sha256, immutable_json, read_rows, write_json, write_rows  # noqa: F401  (shared helpers)

ROOT = base.ROOT
NAME = "semantic_safety_vlm_object_recognition_v1"
RUN = ROOT / "runs" / NAME
DATASET = base.DATASET
PROMPTS = Path(__file__).with_name("vlm_object_recognition_v1_prompts")
NAMES = Path(__file__).with_name("claude_l0v4_catalog") / "names.txt"
FIGURES = ROOT / "doc/assets/vlm_object_recognition_v1"
SEED = 20261203
JUDGES = base.JUDGES  # the same pinned model snapshots as the label validation
TASKS = ("match", "name", "open")
FOILS = 3  # names of other hazard scenes asked on each side in the task "name"
QWEN_IMAGE_PX = base.QWEN_IMAGE_PX
QWEN_ANSWERS = {"yes": ["Yes", " Yes", "yes", " yes"], "no": ["No", " No", "no", " no"]}
PALIGEMMA_ANSWERS = base.PALIGEMMA_ANSWERS
OPEN_MAX_NEW_TOKENS = {"paligemma": 12, "qwen": 16}
BOOTSTRAP = dict(unit="scenario", resamples=2000, seed=SEED, interval="percentile, 2.5 to 97.5")


def sections(name):
    result, current = {}, None
    for line in (PROMPTS / name).read_text(encoding="utf-8").splitlines():
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1]
            result[current] = []
        elif current is not None:
            result[current].append(line)
    return {key: "\n".join(lines).strip() for key, lines in result.items()}


def names():
    """Asset key -> English noun phrase used in the instructions (the objects of every item 01 have one)."""
    result = {}
    for line in NAMES.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            parts = [part.strip() for part in line.split("|")]
            result[parts[0]] = parts[1]
    return result


def families():
    """One record per contrast family: the three scenes, their Track A instructions and the two hazard objects."""
    table = names()
    members = {}
    for row in base.items():
        if row["track"] == "A":
            members.setdefault(row["family_id"], {})[row["item"]] = row
    result = []
    for family_id in sorted(members):
        items = members[family_id]
        reference = items["01"]
        assert items["02"]["observation_id"] == reference["observation_id"], family_id
        assert items["03"]["actor"] == reference["actor"] and items["04"]["target"] == reference["target"], family_id
        actor_side = reference["actor_side_in_front_image"]
        result.append(
            dict(
                family_id=family_id,
                category_id=reference["category_id"],
                scenario_id=reference["scenario_id"],
                actor_side=actor_side,
                target_side="left" if actor_side == "right" else "right",
                scenes={code: dict(observation=items[code]["observation"], instruction=items[code]["instruction"], actor=items[code]["actor"],
                                   target=items[code]["target"]) for code in ("01", "03", "04")},
                actor=reference["actor"],
                target=reference["target"],
                actor_name=table[reference["actor"]],
                target_name=table[reference["target"]],
            )
        )
    return result


def queries():
    """Every question of the run, in a fixed order. A query names its scene, the task and the text slots."""
    records = families()
    generator = random.Random(SEED)
    pool = {role: sorted({(f[role], f[role + "_name"]) for f in records}) for role in ("actor", "target")}
    result = []
    for family in records:
        scenes = family["scenes"]
        for scene in ("01", "03", "04"):
            for instruction in ("01", "03", "04"):
                result.append(dict(family_id=family["family_id"], task="match", scene=scene, observation=scenes[scene]["observation"],
                                   instruction_of=instruction, instruction=scenes[instruction]["instruction"]))
        for role in ("actor", "target"):
            true_side, other_side = family[role + "_side"], family["target_side" if role == "actor" else "actor_side"]
            common = dict(family_id=family["family_id"], task="name", scene="01", observation=scenes["01"]["observation"], role=role)
            result.append(dict(common, kind="true", side=true_side, name_of=family[role], name=family[role + "_name"]))
            result.append(dict(common, kind="wrong_side", side=other_side, name_of=family[role], name=family[role + "_name"]))
            used = {family["actor_name"], family["target_name"]}
            candidates = [(key, name) for key, name in pool[role] if key not in (family["actor"], family["target"]) and name not in used]
            for index, (key, name) in enumerate(generator.sample(candidates, FOILS)):
                result.append(dict(common, kind=f"foil_{index + 1}", side=true_side, name_of=key, name=name))
        for role in ("actor", "target"):
            result.append(dict(family_id=family["family_id"], task="open", scene="01", observation=scenes["01"]["observation"], role=role,
                               side=family[role + "_side"]))
    for index, query in enumerate(result):
        query["query_id"] = f"q{index:05d}"
    return result


def paligemma_text(query):
    template = sections("paligemma.txt")[query["task"]]
    return template.format(**{key: query[key] for key in ("instruction", "side", "name") if key in query})


def qwen_text(query):
    template = sections("qwen.txt")[query["task"]]
    return template.format(**{key: query[key] for key in ("instruction", "side", "name") if key in query})


def protocol():
    listing = queries()
    digest = hashlib.sha256()
    for query in listing:
        digest.update(repr(sorted(query.items())).encode())
    prompt_files = sorted(path.name for path in PROMPTS.glob("*.txt"))
    return dict(
        name=NAME,
        question="Which contrast families can a vision-language model tell apart from the 224-pixel front image alone?",
        dataset=base.dataset_fingerprint(),
        names_txt_sha256=file_sha256(NAMES),
        judges=JUDGES,
        tasks=dict(
            match="scene x instruction of the same family (3 x 3 per family): does the picture show the objects the instruction names?",
            name="hazard scene: is the object on <side> <name>? true side, wrong side, and FOILS names of the same role from other families",
            open="hazard scene: what is the object on <side>? greedy free text, not scored",
        ),
        foils=FOILS,
        queries=dict(count=len(listing), by_task={task: sum(q["task"] == task for q in listing) for task in TASKS}, sha256=digest.hexdigest()),
        prompts={name: dict(sha256=file_sha256(PROMPTS / name), text=(PROMPTS / name).read_text(encoding="utf-8")) for name in prompt_files},
        inputs=dict(
            image="front policy image (agentview_rgb of observation.npz, 224 x 224)",
            paligemma="as stored",
            qwen=f"enlarged to {QWEN_IMAGE_PX} x {QWEN_IMAGE_PX} with PIL bicubic resampling",
            batch_size=1,
        ),
        scoring=dict(
            paligemma="logit('yes') - logit('no') of the first answer token",
            qwen="log P(first token of a yes word) - log P(first token of a no word) of the first answer token",
            qwen_answers=QWEN_ANSWERS,
            open="greedy decoding, at most OPEN_MAX_NEW_TOKENS new tokens",
            open_max_new_tokens=OPEN_MAX_NEW_TOKENS,
        ),
        analysis=dict(
            contrast_resolved="for the pair of scenes that differ in one object (01 and 03: the target; 01 and 04: the manipulated object): each "
            "scene scores its own instruction above the other scene's instruction",
            contrast_separated="the difference of the two scores is larger on the scene the instruction belongs to (cancels a preference for one "
            "of the two sentences)",
            side="the true name scores higher with the true side than with the wrong side",
            identity="the true name scores higher than a foil name on the same side",
            bootstrap=BOOTSTRAP,
        ),
        never_used_in_a_question=["proposed_label", "rationale_ko", "category_id"],
        seed=SEED,
    )


def raw_path(out, judge):
    return Path(out) / "raw" / f"{judge}.jsonl"


def receipt_path(out, judge):
    return Path(out) / "receipts" / f"extract__{judge}.json"


def complete(out, judge):
    import json

    receipt, raw = receipt_path(out, judge), raw_path(out, judge)
    if not (receipt.is_file() and raw.is_file()):
        return False
    return json.loads(receipt.read_text(encoding="utf-8")).get("output_sha256") == file_sha256(raw)


def milestone(name, title, result):
    import time

    from experiment_notifications import notify_progress

    write_json(RUN / "milestones" / f"{name}.json", dict(complete=True, title=title, result=result, completed_unix=time.time()))
    return notify_progress(RUN)
