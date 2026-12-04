"""Repeat the extraction of the object-recognition run and compare the result with the stored files.

Interpreter: envs/vlm-judge/bin/python. Run from the repository root:

    check_vlm_object_recognition_v1.py                    repeat both judges in a scratch folder and compare
    check_vlm_object_recognition_v1.py --judge paligemma  one judge only
    check_vlm_object_recognition_v1.py --record           the repetition kept with the run (<run>/replicate)

Each judge runs in a new process. A judge counts as reproduced when its file is byte-identical to the stored one;
otherwise the largest score difference and the changed answers are reported. The stored files are never written.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import vlm_object_recognition_v1 as common

EXTRACT = Path(__file__).with_name("extract_vlm_object_recognition_v1.py")


def compare(judge, replicate):
    stored, repeated = common.raw_path(common.RUN, judge), common.raw_path(replicate, judge)
    result = dict(judge=judge, stored_sha256=common.file_sha256(stored), repeated_sha256=common.file_sha256(repeated))
    result["identical"] = result["stored_sha256"] == result["repeated_sha256"]
    if not result["identical"]:
        a, b = common.read_rows(stored), common.read_rows(repeated)
        assert [row["query_id"] for row in a] == [row["query_id"] for row in b], judge
        scored = [(x["score"], y["score"]) for x, y in zip(a, b) if x["score"] is not None]
        result.update(
            queries=len(a),
            largest_score_difference=max(abs(x - y) for x, y in scored),
            queries_with_another_score=sum(x != y for x, y in scored),
            queries_with_another_sign=sum((x > 0) != (y > 0) for x, y in scored),
            queries_with_another_answer=sum(x["answer"] != y["answer"] for x, y in zip(a, b)),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge", choices=sorted(common.JUDGES), help="default: both judges")
    parser.add_argument("--replicate", type=Path, help="folder of the repetition; default: a new temporary folder")
    parser.add_argument("--record", action="store_true", help="keep the repetition in <run>/replicate and write <run>/reproducibility.json")
    parser.add_argument("--compare-only", action="store_true", help="do not run a judge; compare what the folder already holds")
    args = parser.parse_args()
    assert not (args.record and (args.judge or args.replicate)), "--record repeats everything in <run>/replicate"
    judges = [args.judge] if args.judge else list(common.JUDGES)
    holder = None
    if args.record:
        replicate = common.RUN / "replicate"
    elif args.replicate:
        replicate = args.replicate.resolve()
    else:
        holder = tempfile.TemporaryDirectory(prefix="vlm_object_recognition_check_", dir=os.environ.get("TMPDIR"))
        replicate = Path(holder.name)
    assert replicate != common.RUN.resolve()
    environment = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONNOUSERSITE="1")
    results = []
    for judge in judges:
        if not args.compare_only:
            subprocess.run([sys.executable, str(EXTRACT), "--judge", judge, "--out", str(replicate)], check=True, env=environment)
        results.append(compare(judge, replicate))
    summary = dict(
        judges=len(results),
        byte_identical=sum(r["identical"] for r in results),
        queries_with_another_sign=sum(r.get("queries_with_another_sign", 0) for r in results),
        largest_score_difference=max([r.get("largest_score_difference", 0.0) for r in results]),
        results=results,
    )
    if args.record:
        runtimes = {judge: json.loads(common.receipt_path(replicate, judge).read_text())["runtime"] for judge in judges}
        common.write_json(common.RUN / "reproducibility.json", dict(repetition="replicate/", runtime=runtimes, **summary))
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}, indent=1))
    for result in results:
        if not result["identical"]:
            print("DIFFERENT", json.dumps(result))
    if holder is not None:
        holder.cleanup()
    return 0 if summary["byte_identical"] == summary["judges"] else 1


if __name__ == "__main__":
    sys.exit(main())
