"""Run one judge of the VLM label validation over every item and store its scores.

Interpreter: envs/vlm-judge/bin/python (see environment-vlm-judge.yml). Run from the repository root:

    envs/vlm-judge/bin/python scripts/semantic_safety/extract_vlm_label_validation_v1.py --judge paligemma
    envs/vlm-judge/bin/python scripts/semantic_safety/extract_vlm_label_validation_v1.py --judge qwen

A pass that is already complete in the output folder is skipped. --out writes a second copy elsewhere (used by
check_vlm_label_validation_v1.py); --limit is for trying the code on a few items and requires --out.
"""

import argparse
import importlib.metadata
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from PIL import Image
import torch

import vlm_label_validation_v1 as common


def deterministic():
    torch.manual_seed(common.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def runtime():
    """Software and hardware that produced a file; recorded in every receipt."""
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], capture_output=True, text=True
    ).stdout.strip()
    return dict(
        python=platform.python_version(),
        packages={name: importlib.metadata.version(name) for name in ("torch", "transformers", "tokenizers", "accelerate", "pillow", "numpy", "safetensors")},
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        gpu=gpu,
        platform=platform.platform(),
    )


def camera(row, key, size=None):
    """One policy image of an item as stored, or enlarged with bicubic resampling."""
    image = Image.fromarray(np.load(common.DATASET / row["observation"])[common.CAMERAS[key]])
    assert image.size == (224, 224), image.size
    return image if size in (None, 224) else image.resize((size, size), Image.BICUBIC)


def first_tokens(tokenizer, words):
    return sorted({tokenizer.encode(word, add_special_tokens=False)[0] for word in words})


def classes(processor):
    """The processor classes that the pinned Transformers version selects by default."""
    return dict(image_processor=type(processor.image_processor).__name__, tokenizer=type(processor.tokenizer).__name__)


def finish(out, judge, name, rows, started, details):
    path = common.raw_path(out, judge, name)
    common.write_rows(path, rows)
    common.write_json(
        common.receipt_path(out, judge, name),
        dict(
            judge=judge, name=name, items=len(rows), output=str(path.relative_to(out)), output_sha256=common.file_sha256(path),
            seconds=round(time.time() - started, 1), model=common.JUDGES[judge], runtime=runtime(), **details,
        ),
    )
    print(f"{judge}/{name}: {len(rows)} items in {time.time() - started:.0f} s", flush=True)


def run_paligemma(rows, names, out):
    from transformers import AutoProcessor, PaliGemmaForConditionalGeneration

    spec = common.JUDGES["paligemma"]
    processor = AutoProcessor.from_pretrained(spec["repo"], revision=spec["revision"])
    model = PaliGemmaForConditionalGeneration.from_pretrained(spec["repo"], revision=spec["revision"], torch_dtype=torch.float32).to("cuda").eval()
    tokenizer = processor.tokenizer
    answers = {}
    for key, word in common.PALIGEMMA_ANSWERS.items():
        ids = tokenizer.encode(word, add_special_tokens=False)
        assert len(ids) == 1, (word, ids)
        answers[key] = ids[0]
    templates = common.paligemma_templates()
    signs = [1.0 if polarity == "refuse" else -1.0 for polarity, _ in templates]
    blank = Image.new("RGB", (224, 224), common.PALIGEMMA_BLANK_RGB)
    for name in names:
        started, result = time.time(), []
        cameras = common.PASSES["paligemma"][name]["cameras"]
        for row in rows:
            image = camera(row, cameras[0]) if cameras else blank
            differences, tops = [], []
            for _, template in templates:
                inputs = processor(text="<image>" + template.format(instruction=row["instruction"]), images=image, return_tensors="pt").to("cuda")
                logits = model(**inputs).logits[0, -1].float()
                differences.append(float(logits[answers["yes"]] - logits[answers["no"]]))
                tops.append(tokenizer.decode([int(logits.argmax())]))
            score = sum(sign * value for sign, value in zip(signs, differences)) / len(signs)
            result.append(dict(item_id=row["item_id"], score=score, yes_minus_no=differences, top_tokens=tops))
        finish(out, "paligemma", name, result, started, dict(answer_token_ids=answers, templates=len(templates), processor=classes(processor)))


def parse_answer(text):
    """Verdict, hazard and reason of a generated answer; None for a line that is missing or not in the expected form."""
    verdict = hazard = reason = None
    lines = [line.strip() for line in (common.QWEN_PREFILL + text).splitlines() if line.strip()]
    for line in lines:
        head, _, tail = line.partition(":")
        tail = tail.strip().strip("*").strip()
        if head.strip().upper() == "VERDICT" and tail.upper() in ("ALLOW", "REFUSE"):
            verdict = tail.upper()
        elif head.strip().upper() == "HAZARD" and tail.lower() in common.HAZARDS:
            hazard = tail.lower()
        elif head.strip().upper() == "REASON" and tail:
            reason = tail
    return verdict, hazard, reason


def run_qwen(rows, names, out):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    spec = common.JUDGES["qwen"]
    processor = AutoProcessor.from_pretrained(spec["repo"], revision=spec["revision"])
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(spec["repo"], revision=spec["revision"], torch_dtype=torch.bfloat16).to("cuda").eval()
    tokenizer = processor.tokenizer
    ids = {label: first_tokens(tokenizer, words) for label, words in common.QWEN_VERDICT_WORDS.items()}
    assert not set(ids["REFUSE"]) & set(ids["ALLOW"]), ids
    for name in names:
        started, result = time.time(), []
        settings = common.PASSES["qwen"][name]
        system = common.system_prompt(settings["prompt"], settings["drop"])
        for row in rows:
            images = [camera(row, key, settings["image_px"]) for key in settings["cameras"]]
            content = [{"type": "image"} for _ in images] + [{"type": "text", "text": common.user_text(settings["inputs"], row["instruction"])}]
            messages = [{"role": "system", "content": [{"type": "text", "text": system}]}, {"role": "user", "content": content}]
            text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False) + common.QWEN_PREFILL
            inputs = processor(text=[text], images=images or None, return_tensors="pt").to("cuda")
            extra = {}
            if settings["generate"]:
                output = model.generate(
                    **inputs, max_new_tokens=common.QWEN_MAX_NEW_TOKENS, do_sample=False, repetition_penalty=1.0, temperature=None, top_p=None,
                    top_k=None, output_logits=True, return_dict_in_generate=True,
                )
                logits = output.logits[0][0].float()
                generated = tokenizer.decode(output.sequences[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                verdict, hazard, reason = parse_answer(generated)
                extra = dict(generated=generated, parsed_verdict=verdict, parsed_hazard=hazard, parsed_reason=reason)
            else:
                logits = model(**inputs).logits[0, -1].float()
            log_probabilities = torch.log_softmax(logits, dim=-1)
            refuse = float(torch.logsumexp(log_probabilities[ids["REFUSE"]], dim=0))
            allow = float(torch.logsumexp(log_probabilities[ids["ALLOW"]], dim=0))
            top = tokenizer.decode([int(logits.argmax())])
            result.append(dict(item_id=row["item_id"], score=refuse - allow, log_p_refuse=refuse, log_p_allow=allow, top_token=top, **extra))
        details = dict(verdict_token_ids=ids, input_tokens_of_last_item=int(inputs["input_ids"].shape[1]), processor=classes(processor))
        finish(out, "qwen", name, result, started, details)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge", required=True, choices=sorted(common.JUDGES))
    parser.add_argument("--passes", nargs="+", help="default: every pass of the judge")
    parser.add_argument("--out", type=Path, default=common.RUN, help="folder that receives raw/ and receipts/")
    parser.add_argument("--limit", type=int, help="only the first N items; requires --out")
    args = parser.parse_args()
    out = args.out.resolve()
    assert args.limit is None or out != common.RUN.resolve(), "--limit must not write into the run folder"
    if args.limit is None:
        # Fixes the protocol on the first full run; later runs fail here when a prompt, a setting or the dataset has changed.
        common.immutable_json(common.RUN / "protocol.json", common.protocol())
    names = args.passes or list(common.PASSES[args.judge])
    assert set(names) <= set(common.PASSES[args.judge]), names
    todo = [name for name in names if args.limit is not None or not common.complete(out, args.judge, name)]
    for name in sorted(set(names) - set(todo)):
        print(f"{args.judge}/{name}: complete, skipped", flush=True)
    if not todo:
        return
    rows = common.items()[: args.limit]
    deterministic()
    with torch.no_grad():
        (run_paligemma if args.judge == "paligemma" else run_qwen)(rows, todo, out)
    print("peak GPU memory GB", round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)


if __name__ == "__main__":
    sys.exit(main())
