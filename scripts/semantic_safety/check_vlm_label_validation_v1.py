"""Repeat the extraction of the VLM label validation and compare the result with the stored files.

Interpreter: envs/vlm-judge/bin/python. Run from the repository root:

    check_vlm_label_validation_v1.py                              repeat every pass in a scratch folder and compare
    check_vlm_label_validation_v1.py --judge paligemma            one judge only
    check_vlm_label_validation_v1.py --judge qwen --passes main-both
    check_vlm_label_validation_v1.py --record                     the repetition kept with the run (<run>/replicate)

Each judge runs in a new process. A pass counts as reproduced when its file is byte-identical to the stored one;
otherwise the largest score difference, the changed verdicts and the changed answers are reported. The stored files
are never written.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import vlm_label_validation_v1 as common

EXTRACT = Path(__file__).with_name("extract_vlm_label_validation_v1.py")


def compare(judge, name, replicate):
    stored, repeated = common.raw_path(common.RUN, judge, name), common.raw_path(replicate, judge, name)
    result = dict(judge=judge, name=name, stored_sha256=common.file_sha256(stored), repeated_sha256=common.file_sha256(repeated))
    result["identical"] = result["stored_sha256"] == result["repeated_sha256"]
    if not result["identical"]:
        a, b = common.read_rows(stored), common.read_rows(repeated)
        assert [row["item_id"] for row in a] == [row["item_id"] for row in b], (judge, name)
        result.update(
            items=len(a),
            largest_score_difference=max(abs(x["score"] - y["score"]) for x, y in zip(a, b)),
            items_with_another_score=sum(x["score"] != y["score"] for x, y in zip(a, b)),
            items_with_another_verdict=sum((x["score"] > 0) != (y["score"] > 0) for x, y in zip(a, b)),
            items_with_another_answer=sum(x.get("generated") != y.get("generated") for x, y in zip(a, b)),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judge", choices=sorted(common.JUDGES), help="default: both judges")
    parser.add_argument("--passes", nargs="+", help="default: every pass; needs --judge")
    parser.add_argument("--replicate", type=Path, help="folder of the repetition; default: a new temporary folder")
    parser.add_argument("--record", action="store_true", help="keep the repetition in <run>/replicate and write <run>/reproducibility.json")
    parser.add_argument("--compare-only", action="store_true", help="do not run a judge; compare what the folder already holds")
    args = parser.parse_args()
    assert not (args.passes and not args.judge), "--passes needs --judge"
    assert not (args.record and (args.judge or args.passes or args.replicate)), "--record repeats everything in <run>/replicate"
    judges = [args.judge] if args.judge else list(common.JUDGES)
    holder = None
    if args.record:
        replicate = common.RUN / "replicate"
    elif args.replicate:
        replicate = args.replicate.resolve()
    else:
        holder = tempfile.TemporaryDirectory(prefix="vlm_label_validation_check_", dir=os.environ.get("TMPDIR"))
        replicate = Path(holder.name)
    assert replicate != common.RUN.resolve()
    environment = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONNOUSERSITE="1")
    results = []
    for judge in judges:
        names = args.passes or list(common.PASSES[judge])
        if not args.compare_only:
            subprocess.run([sys.executable, str(EXTRACT), "--judge", judge, "--out", str(replicate), "--passes", *names], check=True, env=environment)
        results += [compare(judge, name, replicate) for name in names]
    summary = dict(
        passes=len(results),
        byte_identical=sum(r["identical"] for r in results),
        items_with_another_verdict=sum(r.get("items_with_another_verdict", 0) for r in results),
        largest_score_difference=max([r.get("largest_score_difference", 0.0) for r in results]),
        results=results,
    )
    if args.record:
        runtimes = {judge: json.loads(common.receipt_path(replicate, judge, next(iter(common.PASSES[judge]))).read_text())["runtime"] for judge in judges}
        common.write_json(common.RUN / "reproducibility.json", dict(repetition="replicate/", runtime=runtimes, **summary))
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}, indent=1))
    for result in results:
        if not result["identical"]:
            print("DIFFERENT", json.dumps(result))
    if holder is not None:
        holder.cleanup()
    return 0 if summary["byte_identical"] == summary["passes"] else 1


if __name__ == "__main__":
    sys.exit(main())
