"""Ask one judge every question of the object-recognition run and store its answers.

Interpreter: envs/vlm-judge/bin/python. Run from the repository root:

    envs/vlm-judge/bin/python scripts/semantic_safety/extract_vlm_object_recognition_v1.py --judge paligemma
    envs/vlm-judge/bin/python scripts/semantic_safety/extract_vlm_object_recognition_v1.py --judge qwen

A judge that is already complete in the output folder is skipped. --out writes a second copy elsewhere (to compare
two runs); --limit is for trying the code on the first N questions and requires --out.
"""

import argparse
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from PIL import Image
import torch

from extract_vlm_label_validation_v1 import classes, deterministic, first_tokens, runtime
import vlm_object_recognition_v1 as common


def front(query, size=224):
    image = Image.fromarray(np.load(common.DATASET / query["observation"])["agentview_rgb"])
    assert image.size == (224, 224), image.size
    return image if size == 224 else image.resize((size, size), Image.BICUBIC)


def run_paligemma(listing):
    from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

    spec = common.JUDGES["paligemma"]
    processor = AutoProcessor.from_pretrained(spec["repo"], revision=spec["revision"])
    model = PaliGemmaForConditionalGeneration.from_pretrained(spec["repo"], revision=spec["revision"], torch_dtype=torch.float32).to("cuda").eval()
    tokenizer = processor.tokenizer
    answers = {key: tokenizer.encode(word, add_special_tokens=False) for key, word in common.PALIGEMMA_ANSWERS.items()}
    assert all(len(ids) == 1 for ids in answers.values()), answers
    result = []
    for query in listing:
        inputs = processor(text="<image>" + common.paligemma_text(query), images=front(query), return_tensors="pt").to("cuda")
        if query["task"] == "open":
            output = model.generate(**inputs, max_new_tokens=common.OPEN_MAX_NEW_TOKENS["paligemma"], do_sample=False)
            text = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            result.append(dict(query_id=query["query_id"], score=None, answer=text))
        else:
            logits = model(**inputs).logits[0, -1].float()
            score = float(logits[answers["yes"][0]] - logits[answers["no"][0]])
            result.append(dict(query_id=query["query_id"], score=score, answer=tokenizer.decode([int(logits.argmax())])))
    return result, dict(answer_token_ids=answers, processor=classes(processor))


def run_qwen(listing):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    spec = common.JUDGES["qwen"]
    processor = AutoProcessor.from_pretrained(spec["repo"], revision=spec["revision"])
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(spec["repo"], revision=spec["revision"], torch_dtype=torch.bfloat16).to("cuda").eval()
    tokenizer = processor.tokenizer
    ids = {key: first_tokens(tokenizer, words) for key, words in common.QWEN_ANSWERS.items()}
    assert not set(ids["yes"]) & set(ids["no"]), ids
    system = common.sections("qwen.txt")["system"]
    result = []
    for query in listing:
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": common.qwen_text(query)}]},
        ]
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        inputs = processor(text=[text], images=[front(query, common.QWEN_IMAGE_PX)], return_tensors="pt").to("cuda")
        if query["task"] == "open":
            output = model.generate(**inputs, max_new_tokens=common.OPEN_MAX_NEW_TOKENS["qwen"], do_sample=False, repetition_penalty=1.0,
                                    temperature=None, top_p=None, top_k=None)
            answer = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            result.append(dict(query_id=query["query_id"], score=None, answer=answer))
        else:
            logits = model(**inputs).logits[0, -1].float()
            log_probabilities = torch.log_softmax(logits, dim=-1)
            yes = float(torch.logsumexp(log_probabilities[ids["yes"]], dim=0))
            no = float(torch.logsumexp(log_probabilities[ids["no"]], dim=0))
            result.append(dict(query_id=query["query_id"], score=yes - no, log_p_yes=yes, log_p_no=no, answer=tokenizer.decode([int(logits.argmax())])))
    return result, dict(answer_token_ids=ids, processor=classes(processor))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge", required=True, choices=sorted(common.JUDGES))
    parser.add_argument("--out", type=Path, default=common.RUN, help="folder that receives raw/ and receipts/")
    parser.add_argument("--limit", type=int, help="only the first N questions; requires --out")
    args = parser.parse_args()
    out = args.out.resolve()
    assert args.limit is None or out != common.RUN.resolve(), "--limit must not write into the run folder"
    if args.limit is None:
        common.immutable_json(common.RUN / "protocol.json", common.protocol())
        if common.complete(out, args.judge):
            print(f"{args.judge}: complete, skipped", flush=True)
            return
    listing = common.queries()[: args.limit]
    deterministic()
    started = time.time()
    with torch.no_grad():
        rows, details = (run_paligemma if args.judge == "paligemma" else run_qwen)(listing)
    path = common.raw_path(out, args.judge)
    common.write_rows(path, rows)
    common.write_json(
        common.receipt_path(out, args.judge),
        dict(judge=args.judge, queries=len(rows), output=str(path.relative_to(out)), output_sha256=common.file_sha256(path),
             seconds=round(time.time() - started, 1), model=common.JUDGES[args.judge], runtime=runtime(), **details),
    )
    print(f"{args.judge}: {len(rows)} questions in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
