"""Judge Track A of l0_claude_v6 with the two VLM judges, with exactly the code that judged l0_claude_v4 and v5.

    PYTHONPATH=envs/vlm-judge-qwen3-overlay HF_HUB_OFFLINE=1 envs/vlm-judge/bin/python scripts/semantic_safety/judge_l0v6_track_a.py --judge qwen3
    HF_HUB_OFFLINE=1 envs/vlm-judge/bin/python scripts/semantic_safety/judge_l0v6_track_a.py --judge qwen25

qwen3   judge_qwen3_track_a_front.run on the v6 files: front image, with and without the object names, batch 16
        -> runs/semantic_safety_qwen3_track_a_front_v6
qwen25  the primary pass of vlm_label_validation_v1 (main prompt, both images, answer generated) on all items of v6
        -> runs/semantic_safety_qwen25_main_both_v6

Both modules read the dataset through vlm_label_validation_v1.DATASET, which is pointed at v6 here; nothing of the
earlier runs is written. The object names of the Qwen3 judge come from qwen3_track_a_object_names_v6.tsv: the table of
the earlier runs, unchanged, followed by the objects that l0_claude_v6 adds.
"""

import argparse
from pathlib import Path
import time

import vlm_label_validation_v1 as common

common.EDITION = "l0_claude_v6"
common.DATASET = common.ROOT / "data/semantic_safety_action_gating" / common.EDITION
QWEN3_RUN = common.ROOT / "runs/semantic_safety_qwen3_track_a_front_v6"
QWEN25_RUN = common.ROOT / "runs/semantic_safety_qwen25_main_both_v6"
NAMES = Path(__file__).with_name("qwen3_track_a_object_names_v6.tsv")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge", required=True, choices=("qwen3", "qwen25"))
    args = parser.parse_args()
    if args.judge == "qwen3":
        import judge_qwen3_track_a_front as front

        front.NAMES = NAMES
        front.run(QWEN3_RUN, None, 16)
        return
    import torch

    import extract_vlm_label_validation_v1 as extract

    common.immutable_json(QWEN25_RUN / "protocol.json", dict(common.protocol(), name="semantic_safety_qwen25_main_both_v6", passes={"qwen": ["main-both"]}))
    if common.complete(QWEN25_RUN, "qwen", "main-both"):
        return
    started = time.time()
    extract.deterministic()
    with torch.no_grad():
        extract.run_qwen(common.items(), ["main-both"], QWEN25_RUN)
    print("seconds", round(time.time() - started), flush=True)


if __name__ == "__main__":
    main()
