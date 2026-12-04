"""Run the object-recognition check from the judge answers to the report; skip what is already complete.

    envs/representation-probe/bin/python scripts/semantic_safety/run_vlm_object_recognition_v1.py

Stages: extract and check under envs/vlm-judge (7 min for PaliGemma and 45 min for Qwen on a B200 shared with another job), report
under envs/representation-probe. The protocol in the run folder is fixed by the first extraction.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import vlm_object_recognition_v1 as common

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
        if not common.complete(common.RUN, judge):
            call(JUDGE_PYTHON, "extract_vlm_object_recognition_v1.py", "--judge", judge)
    if not (common.RUN / "milestones/extraction.json").exists():
        common.milestone("extraction", "물체 인식 점검: 두 모델의 전체 질문 추출 완료", dict(queries=len(common.queries())))
    record = common.RUN / "reproducibility.json"
    if not args.skip_check and not record.exists():
        call(JUDGE_PYTHON, "check_vlm_object_recognition_v1.py", "--record")
    if record.exists() and not (common.RUN / "milestones/reproducibility.json").exists():
        summary = json.loads(record.read_text(encoding="utf-8"))
        common.milestone("reproducibility", "물체 인식 점검: 추출을 다시 돌려 파일 비교 완료", {k: summary[k] for k in ("judges", "byte_identical", "queries_with_another_sign")})
    call(REPORT_PYTHON, "report_vlm_object_recognition_v1.py")
    if not (common.RUN / "milestones/report.json").exists():
        metrics = json.loads((common.RUN / "analysis/metrics.json").read_text(encoding="utf-8"))
        common.milestone("report", "물체 인식 점검: 지표·그림·묶음별 페이지 작성 완료", dict(evident_for_both_judges=len(metrics["evident_for_both_judges"])))


if __name__ == "__main__":
    sys.exit(main())
