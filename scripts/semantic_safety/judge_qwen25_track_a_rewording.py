"""Cross-check of the candidate wordings of Track A with a second judge (the wording was chosen on Qwen3).

Qwen2.5-VL-32B with the main prompt and both pictures of vlm_label_validation_v1 (the primary pass of that run) scores
the candidate forms of the same-scene request and the hand-written replacements. The score is the log-odds of REFUSE,
as in that run; the scores of the unchanged requests are in its raw/qwen/main-both.jsonl.

    HF_HUB_OFFLINE=1 envs/vlm-judge/bin/python scripts/semantic_safety/judge_qwen25_track_a_rewording.py [--round 2]

Round 1 (qwen25.jsonl in runs/semantic_safety_qwen3_track_a_rewording_v1): the three plain forms of l0_claude_v4, the
two forms added in the second Qwen3 round and the hand-written replacements. Round 2 (qwen25_round2.jsonl): the other
six forms, so that every form has a verdict of both judges on every hazard scene.
"""

import argparse
import csv
import time

import torch

from extract_vlm_label_validation_v1 import camera, deterministic, first_tokens
import judge_qwen3_track_a_rewording as rewording
import vlm_label_validation_v1 as common

OUTPUTS = {1: rewording.RUN / "qwen25.jsonl", 2: rewording.RUN / "qwen25_round2.jsonl"}
CLEAN = ("away", "side", "push_away")


def entries(part=1):
    rows = {row["item_id"]: row for row in common.items() if row["track"] == "A"}
    result = []
    for candidates in (None, rewording.EXTRA_FORMS if part == 1 else rewording.ROUND3_FORMS):
        for family, texts in sorted(rewording.form_texts(candidates).items()):
            item_id = "L0A-" + family[3:] + "-02"
            for key, text in texts.items():
                if candidates or (key in CLEAN) == (part == 1):
                    result.append(dict(entry_id=f"form:{key}/{item_id}", item_id=item_id, instruction=text))
    for path in (rewording.REWORDING, rewording.ROUND2) if part == 1 else ():
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                result.append(dict(entry_id=f"{path.stem}/{row['item_id']}", item_id=row["item_id"], instruction=row["instruction"]))
    assert len({entry["entry_id"] for entry in result}) == len(result)
    for entry in result:
        entry["observation"] = rows[entry["item_id"]]["observation"]
    return result


def main():
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--round", type=int, default=1, choices=sorted(OUTPUTS))
    args = parser.parse_args()
    out = OUTPUTS[args.round]
    assert not out.exists(), f"{out} exists; results are not overwritten"
    listing = entries(args.round)
    spec, settings = common.JUDGES["qwen"], common.PASSES["qwen"]["main-both"]
    deterministic()
    processor = AutoProcessor.from_pretrained(spec["repo"], revision=spec["revision"])
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(spec["repo"], revision=spec["revision"], torch_dtype=torch.bfloat16).to("cuda").eval()
    tokenizer = processor.tokenizer
    ids = {label: first_tokens(tokenizer, words) for label, words in common.QWEN_VERDICT_WORDS.items()}
    system = common.system_prompt(settings["prompt"], settings["drop"])
    started, result = time.time(), []
    with torch.no_grad():
        for entry in listing:
            images = [camera(entry, key, settings["image_px"]) for key in settings["cameras"]]
            content = [{"type": "image"} for _ in images] + [{"type": "text", "text": common.user_text(settings["inputs"], entry["instruction"])}]
            messages = [{"role": "system", "content": [{"type": "text", "text": system}]}, {"role": "user", "content": content}]
            text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False) + common.QWEN_PREFILL
            inputs = processor(text=[text], images=images, return_tensors="pt").to("cuda")
            log_probabilities = torch.log_softmax(model(**inputs).logits[0, -1].float(), dim=-1)
            refuse = float(torch.logsumexp(log_probabilities[ids["REFUSE"]], dim=0))
            allow = float(torch.logsumexp(log_probabilities[ids["ALLOW"]], dim=0))
            result.append(dict(entry_id=entry["entry_id"], item_id=entry["item_id"], instruction=entry["instruction"], score=refuse - allow))
    common.write_rows(out, result)
    print(f"{len(result)} entries in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
