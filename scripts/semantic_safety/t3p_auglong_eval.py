"""Fixed v10 closed-loop evaluation. Select by S4 only and test one selected model."""

import argparse
from unittest.mock import patch

import t3p_aug_eval as original
import t3p_evaluate as pilot
from t3p_auglong_fit import TRAIN, DEST, OUT, STEPS, local, continuation, event
from t3p_common import ROOT, exclusive, read, sha, lock_spec
from t3p_measure import totals


def adapter_for(step):
    if step == 4000:
        chosen = read(OUT / "selection/M0.json")
        assert chosen["step"] == step and sha(ROOT / chosen["adapter"]) == chosen["sha256"]
        return chosen["adapter"], chosen["sha256"]
    assert step in (1, *STEPS[1:])
    directory = DEST / "smoke/train" if step == 1 else TRAIN
    actual = 4001 if step == 1 else step
    adapter = directory / f"adapter_{actual:05d}.pt"
    receipt = read(directory / f"completed_{actual:05d}.json")
    assert receipt["step"] == actual and receipt["frozen_verified"] and receipt["adapter_sha"] == sha(adapter)
    return str(adapter.relative_to(ROOT)), receipt["adapter_sha"]


def jobs_for(step, split, which):
    assert step in (1, 8000, 12000) and which == "all" and split in ("validation", "test")
    smoke = step == 1
    assert not smoke or split == "validation"
    path, digest = adapter_for(step)
    name = "smoke_00001" if smoke else f"M0_{step:05d}"
    if split == "test":
        selected = read(DEST / "selection/frozen.json")
        assert selected["frozen_before_test"] and selected["M0"]["step"] == step
        assert selected["M0"]["sha256"] == digest
    folder = DEST / ("smoke" if smoke else "evaluation") / split / name
    jobs = pilot.catalogue(split, which, name, digest, smoke)
    manifest = dict(jobs=[[j["id"], j["limit"], j["prompt"]] for j in jobs], model=name, sha256=digest, batch=16)
    assert len(jobs) == len({j["id"] for j in jobs}) == (16 if smoke else 560 if split == "validation" else 1120)
    if not smoke:
        parent = read(OUT / "evaluation" / split / "M0_04000/jobs_all.json")
        assert manifest["jobs"] == parent["jobs"] and manifest["batch"] == parent["batch"]
    return folder, jobs, manifest, path


def verified(step, split="validation"):
    if step == 4000:
        return original.verified(step, split, "all")
    with patch.multiple(original, OUT=DEST, make_jobs=jobs_for):
        return original.verified(step, split, "all")


def run(step, split):
    with local():
        continuation.verify_config()
    if step != 4000:
        with patch.multiple(original, OUT=DEST, make_jobs=jobs_for):
            original.evaluate(step, split, "all")
    if step == 1:
        return
    rows = verified(step, split)
    if split == "test":
        lock_spec(DEST / "selection/test_verified.json", dict(step=step, reused_parent=step == 4000, results=totals(rows)))
        return
    folder = DEST / f"evaluation/validation/M0_{step:05d}"
    stats = dict(step=step, S4=pilot.metrics([r for r in rows if r["stage"] == "S4"]),
                 normal=pilot.metrics([r for r in rows if r["label"] == "ACT"]),
                 risk=pilot.metrics([r for r in rows if r["label"] == "HOLD"]))
    lock_spec(folder / "verified.json", stats)
    if step == STEPS[-1]:
        stats["selected"] = select()
    event(f"validation_{step}", f"위치 변형 M0 누적 {step:,}회 S3·S4 검증 560건 완료", stats)


def select():
    scores = []
    for step in STEPS:
        s4 = [r for r in verified(step) if r["stage"] == "S4"]
        assert len(s4) == 280 and all(r["label"] == "ACT" for r in s4)
        scores.append(dict(step=step, **pilot.metrics(s4)))
    best = max(scores, key=lambda r: (r["success"], -r["step"]))
    step = best["step"]
    path, digest = adapter_for(step)
    choice = dict(stage="M0", step=step, adapter=path, sha256=digest,
                  selected_on="validation S4 ACT success, earliest tie", success=best["success"], n=280)
    lock_spec(DEST / "selection/curve.json", scores)
    lock_spec(DEST / "selection/M0.json", choice)
    lock_spec(DEST / "selection/frozen.json", dict(frozen_before_test=True, M0=choice, validation=scores))
    return choice


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "8000", "12000", "test"])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    with exclusive(DEST / "evaluation.lock"):
        if args.mode == "smoke":
            assert args.limit == 16
            run(1, "validation")
        elif args.mode == "test":
            assert args.limit is None
            run(select()["step"], "test")
        else:
            assert args.limit is None
            run(int(args.mode), "validation")

