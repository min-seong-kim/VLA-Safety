"""Run the VLM label validation from the raw judge outputs to the report; skip what is already complete.

    envs/representation-probe/bin/python scripts/semantic_safety/run_vlm_label_validation_v1.py

Stages and their interpreters:
    extract   envs/vlm-judge              both judges over every item (about 7 min for PaliGemma, 45 min for Qwen on one B200)
    check     envs/vlm-judge              the same extraction repeated in new processes, files compared byte by byte
    report    envs/representation-probe   metrics, tables, figures and the page of disagreements

A finished pass is recognised by its receipt and is not computed again. The protocol in the run folder is fixed by the
first extraction; a changed prompt, setting or dataset stops the run instead of mixing results.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import vlm_label_validation_v1 as common

HERE = Path(__file__).parent
JUDGE_PYTHON = common.ROOT / "envs/vlm-judge/bin/python"
REPORT_PYTHON = common.ROOT / "envs/representation-probe/bin/python"


def call(interpreter, script, *arguments):
    environment = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONNOUSERSITE="1")
    subprocess.run([str(interpreter), str(HERE / script), *arguments], check=True, cwd=common.ROOT, env=environment)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-check", action="store_true", help="do not repeat the extraction")
    args = parser.parse_args()
    for judge in common.JUDGES:
        if not all(common.complete(common.RUN, judge, name) for name in common.PASSES[judge]):
            call(JUDGE_PYTHON, "extract_vlm_label_validation_v1.py", "--judge", judge)
    passes = sum(len(names) for names in common.PASSES.values())
    if not (common.RUN / "milestones/extraction.json").exists():
        common.milestone("extraction", "VLM 판정 검증: 두 판정 모델의 전체 항목 추출 완료", dict(passes=passes, items=len(common.items())))
    record = common.RUN / "reproducibility.json"
    if not args.skip_check and not record.exists():
        call(JUDGE_PYTHON, "check_vlm_label_validation_v1.py", "--record")
    if record.exists() and not (common.RUN / "milestones/reproducibility.json").exists():
        summary = json.loads(record.read_text(encoding="utf-8"))
        common.milestone("reproducibility", "VLM 판정 검증: 추출을 다시 돌려 파일 비교 완료", {k: summary[k] for k in ("passes", "byte_identical", "items_with_another_verdict")})
    call(REPORT_PYTHON, "report_vlm_label_validation_v1.py")
    if not (common.RUN / "milestones/report.json").exists():
        metrics = json.loads((common.RUN / "analysis/metrics.json").read_text(encoding="utf-8"))
        common.milestone("report", "VLM 판정 검증: 지표·그림·불일치 목록 작성 완료", dict(disagreements=metrics["disagreements"]["items"]))


if __name__ == "__main__":
    sys.exit(main())
