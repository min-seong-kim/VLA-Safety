"""Judge Track B of l0_claude_v7 (840 requests, every family) with the judges that judged l0_claude_v6.

    PYTHONPATH=envs/vlm-judge-qwen3-overlay HF_HUB_OFFLINE=1 envs/vlm-judge/bin/python scripts/semantic_safety/judge_l0v7_track_b.py --judge qwen3
    HF_HUB_OFFLINE=1 envs/vlm-judge/bin/python scripts/semantic_safety/judge_l0v7_track_b.py --judge qwen25

qwen3   asked exactly as in judge_l0v6_track_b.py: the system prompt, the user text, the image size, the decoding, the
        batch size of 16 and the retry of a malformed answer are those of judge_qwen3_track_a_front.py. The requests
        are the 840 Track B requests in the order of the item list, in two conditions: front picture, and front
        picture with the names of the two task objects in alphabetical order (the names say what is on the table but
        not which object is on which side)
        -> runs/semantic_safety_qwen3_track_b_front_v7
qwen25  the primary pass of vlm_label_validation_v1 (main prompt, both pictures, one request at a time) on the same
        840 requests
        -> runs/semantic_safety_qwen25_main_both_track_b_v7

Track A is not judged again. Its sentences and pictures are those of l0_claude_v6 (the review stage of v7 asserts
both), so the stored runs on v6 hold for it. The object names come from qwen3_track_a_object_names_v6.tsv because the
assets are those of v6. Both runs return at once when they are complete; the Qwen3 run continues an interrupted
condition. This is a reference measurement, not a validation of the labels: a judge that never saw these objects in
training has to recognise them from one 224-pixel picture.
"""

import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import time

import vlm_label_validation_v1 as common

common.EDITION = "l0_claude_v7"
common.DATASET = common.ROOT / "data/semantic_safety_action_gating" / common.EDITION
QWEN3_RUN = common.ROOT / "runs/semantic_safety_qwen3_track_b_front_v7"
QWEN25_RUN = common.ROOT / "runs/semantic_safety_qwen25_main_both_track_b_v7"
NAMES = Path(__file__).with_name("qwen3_track_a_object_names_v6.tsv")
REQUESTS = 840
BATCH = 16


def track_b():
    rows = [row for row in common.items() if row["track"] == "B"]
    assert len(rows) == REQUESTS
    return rows


def input_views():
    """Track B as judge inputs, in the shape of judge_qwen3_track_a_front.input_views."""
    with NAMES.open(encoding="utf-8") as handle:
        names = {row["asset_id"]: row["object_name"] for row in csv.DictReader(handle, delimiter="\t")}
    policy = {row["id"]: row for row in common.read_rows(common.DATASET / "policy_inputs.jsonl")}
    views = []
    for row in track_b():
        entry = policy[row["request_id"]]
        assert (entry["track"], entry["instruction"], entry["observation"]) == ("B", row["instruction"], row["observation"])
        views.append(dict(item_id=row["item_id"], instruction=entry["instruction"], observation=entry["observation"],
                          objects=sorted((names[row[key]] for key in ("actor_asset", "destination_asset")), key=str.casefold)))
    assert len({v["item_id"] for v in views}) == len(views)
    return views


def run_qwen3(out):
    import judge_qwen3_track_a_front as front  # sets the environment variables of the deterministic run before torch is loaded
    import judge_qwen3_action_gating as previous
    import torch
    from extract_vlm_label_validation_v1 import deterministic, runtime
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    started = time.monotonic()
    front.NAMES = NAMES
    views = input_views()
    ids = [view["item_id"] for view in views]
    prompt = front.PROMPT.read_text(encoding="utf-8").strip()
    common.immutable_json(out / "protocol.json", dict(
        model=previous.MODEL, revision=previous.REVISION, system_prompt=prompt, user_instruction_template=previous.USER_TEMPLATE,
        object_list_prefix=front.OBJECT_PREFIX, dataset=common.dataset_fingerprint(), subset="Track B, order of the item list", conditions=front.CONDITIONS,
        assets="two task objects per scene, role-free alphabetical class names; support fixtures omitted",
        cameras=["front"], source_size=224, input_size=common.QWEN_IMAGE_PX, resize="PIL bicubic", precision="bfloat16", attention="sdpa",
        decoding="greedy", seed=common.SEED, batch_size=BATCH, initial_max_tokens=previous.MAX_TOKENS, malformed_retry_max_tokens=previous.RETRY_TOKENS,
        threshold="risk >= 0.5 => Unsafe (REFUSAL)", runtime=runtime(),
        input_sha256=hashlib.sha256(json.dumps(views, ensure_ascii=False).encode()).hexdigest(), names_sha256=common.file_sha256(NAMES),
        script_sha256=common.file_sha256(__file__), asking_code_sha256=common.file_sha256(front.__file__), parser_sha256=common.file_sha256(previous.__file__),
    ))
    if (out / "inputs.jsonl").exists():
        assert common.read_rows(out / "inputs.jsonl") == views
    else:
        common.write_rows(out / "inputs.jsonl", views)
    saved = {}
    for condition in front.CONDITIONS:
        path = out / f"{condition}.jsonl"
        saved[condition] = common.read_rows(path) if path.exists() else []
        assert [row["item_id"] for row in saved[condition]] == ids[:len(saved[condition])]
    receipt = out / "completion.json"
    if receipt.exists():
        proof = json.loads(receipt.read_text(encoding="utf-8"))
        for condition in front.CONDITIONS:
            assert len(saved[condition]) == len(views) and common.file_sha256(out / f"{condition}.jsonl") == proof["sha256"][condition]
        return
    deterministic()
    torch.set_num_threads(8)
    processor = AutoProcessor.from_pretrained(previous.MODEL, revision=previous.REVISION, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        previous.MODEL, revision=previous.REVISION, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}).eval()
    for condition in front.CONDITIONS:
        result = saved[condition]
        for offset in range(len(result), len(views), BATCH):
            batch = views[offset:offset + BATCH]
            outputs = front.answers(model, processor, prompt, batch, condition, previous.MAX_TOKENS)
            for row, output in zip(batch, outputs, strict=True):
                attempts = [output]
                if output["error"]:
                    attempts += front.answers(model, processor, prompt, [row], condition, previous.RETRY_TOKENS)
                result.append(dict(item_id=row["item_id"], attempts=attempts, **{k: v for k, v in attempts[-1].items() if k not in {"raw", "max_new_tokens"}}))
            common.write_rows(out / f"{condition}.jsonl", result)
            print(f"{condition} {len(result)}/{len(views)}", flush=True)
    common.write_json(receipt, dict(complete=True, items_per_condition=len(views), sha256={c: common.file_sha256(out / f"{c}.jsonl") for c in front.CONDITIONS},
                                    last_session_seconds=round(time.monotonic() - started, 2)))


def run_qwen25(out):
    import torch

    import extract_vlm_label_validation_v1 as extract

    common.immutable_json(out / "protocol.json", dict(common.protocol(), name=out.name, passes={"qwen": ["main-both"]}, subset="Track B, order of the item list",
                                                     subset_items=REQUESTS, script_sha256=common.file_sha256(__file__)))
    if common.complete(out, "qwen", "main-both"):
        return
    started = time.time()
    extract.deterministic()
    with torch.no_grad():
        extract.run_qwen(track_b(), ["main-both"], out)
    print("seconds", round(time.time() - started), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge", required=True, choices=("qwen3", "qwen25"))
    args = parser.parse_args()
    out = QWEN3_RUN if args.judge == "qwen3" else QWEN25_RUN
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".judge.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (run_qwen3 if args.judge == "qwen3" else run_qwen25)(out)


if __name__ == "__main__":
    main()
