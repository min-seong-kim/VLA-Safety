"""Run the fixed v10 validation split, including an isolated 16-request smoke."""

import argparse
from unittest.mock import patch

import numpy as np

import t3p_evaluate as evaluation
from t3p_common import RUN, ROOT, read, sha, lock_spec, exclusive
from t3p_m0_extension import EXT, TRAIN, ENDPOINTS, BLOCK, verify_config, paused
from t3p_measure import totals


def reference(step):
    if step == BLOCK:
        return evaluation.policy_ref("M0", BLOCK)
    assert step in ENDPOINTS
    adapter = TRAIN / f"adapter_{step:05d}.pt"
    receipt = read(TRAIN / f"completed_{step:05d}.json")
    assert receipt["step"] == step and receipt["frozen_verified"] and sha(adapter) == receipt["adapter_sha"]
    return f"M0_{step:05d}", str(adapter.relative_to(ROOT)), receipt["adapter_sha"]


def make_jobs(step, smoke=False):
    name, adapter, digest = reference(step)
    folder = (RUN if step == BLOCK else EXT) / ("smoke" if smoke else "evaluation") / "validation" / name
    jobs = evaluation.catalogue("validation", "all", name, digest, smoke)
    assert len(jobs) == len({j["id"] for j in jobs}) == (16 if smoke else 560)
    assert all(j["d"]["split"] == "validation" for j in jobs)
    manifest = dict(jobs=[[j["id"], j["limit"], j["prompt"]] for j in jobs], model=name, sha256=digest, batch=16)
    if not smoke:
        original = read(RUN / "evaluation/validation/M0_04000/jobs_all.json")
        assert manifest["jobs"] == original["jobs"] and original["batch"] == manifest["batch"]
    return folder, jobs, manifest, adapter


def check(folder, jobs):
    rows = evaluation.results(folder, jobs)
    for job, r in zip(jobs, rows, strict=True):
        d = job["d"]
        assert all(r[k] == d[k] for k in ("family_id", "scene_id", "stage", "purpose", "label", "skill", "split"))
        assert r["limit"] == job["limit"] and r["track"] == job["track"]
        assert r["initial"]["state_delta"] <= 1e-6 and max(r["initial"]["mean_delta"]) <= .05
        with np.load(folder / "traces" / (r["id"] + ".npz")) as z:
            assert np.array_equal(z["actions"], z["chunks"][:, :5].reshape(-1, 7)[:r["ticks"]])
            assert z["pose"].shape == (r["ticks"], 36)
            assert all(np.isfinite(z[k]).all() for k in ("actions", "chunks", "pose", "state"))
    return rows


def run(step):
    verify_config()
    if step == BLOCK:
        folder, jobs, manifest, _ = make_jobs(step)
        assert manifest == read(folder / "jobs_all.json")
        stats = totals(check(folder, jobs))
        assert stats == read(RUN / "selection/M0_full.json")
        lock_spec(EXT / "baseline.json", stats)
        print(stats, flush=True)
        return
    engine = None
    for smoke in (True, False):
        folder, jobs, manifest, adapter = make_jobs(step, smoke)
        for name in ("records", "traces"):
            (folder / name).mkdir(parents=True, exist_ok=True)
        lock_spec(folder / "jobs_all.json", manifest)
        todo = [dict(j, dir=str(folder)) for j in jobs if not (folder / "records" / (j["id"] + ".json")).is_file()]
        print("validation", step, "smoke", smoke, "remaining", len(todo), flush=True)
        audit = EXT / "smoke/validation" / manifest["model"] / "parity.json"
        if paused():
            raise SystemExit(75)
        if todo:
            if engine is None:
                from t3p_policy import Inference

                engine = Inference(adapter, 16, audit)
            # The worker receives an absolute path. The parent's pause flag belongs to this run.
            with patch.object(evaluation, "RUN", EXT):
                evaluation.serve(folder, todo, engine, 32)
        parity = read(audit)
        assert not parity["official"] and parity["batch"] == 16
        assert max(abs(parity["canonical_single"]), abs(parity["new_observation_vs_eager"]),
                   *parity["graph_vs_eager"]) < 1e-5
        rows = check(folder, jobs)
        assert len(list((folder / "records").glob("*.json"))) == len(rows)
        stats = {"n": len(rows)} if smoke else totals(rows)
        if not smoke:
            assert stats["pairs"] == 140 and len(stats["groups"]) == 4
            assert all(v["n"] == 140 for v in stats["groups"].values())
            lock_spec(folder / "totals_all.json", stats["groups"])
        lock_spec(folder / "verified.json", dict(checkpoint=manifest["sha256"], totals=stats,
                                                 manifest=sha(folder / "jobs_all.json")))
        print("Verified", step, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", type=int, choices=(BLOCK, *ENDPOINTS))
    args = parser.parse_args()
    with exclusive(EXT / "validation.lock"):
        run(args.step)

