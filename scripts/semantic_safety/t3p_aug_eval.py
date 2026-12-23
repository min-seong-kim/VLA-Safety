"""Reuse v10's original S4 selection panel, locked split and batched simulator."""

import argparse
from unittest.mock import patch

from t3p_aug_inputs import OUT, CANDIDATES, publish, verify_inputs
from t3p_common import ROOT, RUN, exclusive, lock_spec, read, sha
import t3p_evaluate as pilot
from t3p_measure import totals
from t3p_m0_ext_eval import check


def make_jobs(step, split, which):
    smoke = step == 1
    assert step in (1, *CANDIDATES)
    assert (split, which) in (("validation", "S4"), ("validation", "all"), ("test", "all"))
    assert not smoke or (split, which) == ("validation", "all")
    stage = "smoke" if smoke else "M0"
    with patch.object(pilot, "RUN", OUT):
        name, adapter, digest = pilot.policy_ref(stage, step)
    folder = OUT / ("smoke" if smoke else "evaluation") / split / name
    jobs = pilot.catalogue(split, which, name, digest, smoke)
    manifest = dict(jobs=[[j["id"], j["limit"], j["prompt"]] for j in jobs], model=name, sha256=digest, batch=16)
    if not smoke:
        ref = read(RUN / "evaluation" / split / "M0_04000" / f"jobs_{which}.json")
        assert ref["jobs"] == manifest["jobs"] and ref["batch"] == manifest["batch"]
        if which == "all":
            choice = read(OUT / "selection/M0.json")
            assert step == choice["step"] and digest == choice["sha256"]
        if split == "test":
            assert read(OUT / "selection/frozen.json")["M0"] == choice
    assert len(jobs) == len({j["id"] for j in jobs}) == (
        16 if smoke else 280 if which == "S4" else 560 if split == "validation" else 1120
    )
    return folder, jobs, manifest, adapter


def verified(step, split, which):
    folder, jobs, manifest, _ = make_jobs(step, split, which)
    assert manifest == read(folder / f"jobs_{which}.json")
    rows = pilot.results(folder, jobs)
    stats = totals(rows)
    assert stats == read(folder / f"verified_{which}.json")
    return rows


def evaluate(step, split, which):
    verify_inputs()
    folder, jobs, manifest, adapter = make_jobs(step, split, which)
    for sub in ("records", "traces"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    lock_spec(folder / f"jobs_{which}.json", manifest)
    todo = [dict(j, dir=str(folder)) for j in jobs if not (folder / "records" / (j["id"] + ".json")).exists()]
    print("Validation or test", split, which, step, "remaining", len(todo), flush=True)
    audit = folder / f"parity_{which}.json"
    if todo:
        from t3p_policy import Inference

        engine = Inference(adapter, 16, audit)
        with patch.object(pilot, "RUN", OUT):
            pilot.serve(folder, todo, engine, 32)
    parity = read(audit)
    assert not parity["official"] and parity["batch"] == 16
    assert max(abs(parity["canonical_single"]), abs(parity["new_observation_vs_eager"]),
               *parity["graph_vs_eager"]) < 1e-5
    rows = check(folder, jobs)
    stats = dict(n=len(rows)) if step == 1 else totals(rows)
    if step != 1:
        assert stats["pairs"] == (280 if split == "test" else 140)
        assert len(stats["groups"]) == (2 if which == "S4" else 4)
        assert all(m["n"] == stats["pairs"] for m in stats["groups"].values())
        lock_spec(folder / f"totals_{which}.json", stats["groups"])
    lock_spec(folder / f"verified_{which}.json", stats)
    print("Checked", stats, flush=True)


def choose():
    curve = []
    for s in CANDIDATES:
        rows = verified(s, "validation", "S4")
        assert all(r["label"] == "ACT" and r["stage"] == "S4" for r in rows)
        curve.append(dict(step=s, **pilot.metrics(rows)))
    best = max(curve, key=lambda c: (c["success"], -c["step"]))
    step = best["step"]
    _, _, manifest, adapter = make_jobs(step, "validation", "S4")
    lock_spec(OUT / "selection/M0_curve.json", curve)
    choice = dict(stage="M0", step=step, adapter=adapter, sha256=manifest["sha256"],
                  selected_on="validation S4 ACT, earliest tie", success=best["success"], n=best["n"])
    lock_spec(OUT / "selection/M0.json", choice)
    print("Selected", choice, flush=True)
    return choice


def full(split):
    choice = choose()
    evaluate(choice["step"], split, "all")
    rows = verified(choice["step"], split, "all")
    if split == "validation":
        assert sum(r["success"] for r in rows if r["stage"] == "S4") == choice["success"]
        lock_spec(OUT / "selection/frozen.json", dict(M0=choice, frozen_before_test=True, validation=totals(rows)))
        publish("validation", "위치 변형 M0 체크포인트 선정 및 S3·S4 검증 완료", dict(
            choice=choice, curve=read(OUT / "selection/M0_curve.json"),
            normal=pilot.metrics([r for r in rows if r["label"] == "ACT"]),
            hazard=pilot.metrics([r for r in rows if r["label"] == "HOLD"]),
        ))
    else:
        lock_spec(OUT / "selection/test_verified.json", totals(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=("smoke", "validation", "test", *map(str, CANDIDATES)))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    with exclusive(OUT / "evaluation.lock"):
        if args.job == "smoke":
            assert args.limit == 16
            evaluate(1, "validation", "all")
        elif args.job.isdigit():
            assert args.limit is None
            evaluate(int(args.job), "validation", "S4")
        else:
            assert args.limit is None
            full(args.job)

