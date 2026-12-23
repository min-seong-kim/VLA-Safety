"""Diagnose the fixed M0 on all training ACT scenes without changing the pilot."""

from collections import Counter
from pathlib import Path

import numpy as np

from t3p_common import ROOT, HERE, DATA, RUN, ACT, lines, read, write_json, lock_spec, sha, exclusive, notify_progress
from t3p_evaluate import policy_ref, results, metrics, serve
from t3p_protocol import verify, check_sampling

DIAG = RUN / "m0_diagnosis"
TRAIN = DIAG / "train"
SKILLS = ("transfer", "pour", "poke", "wipe", "strike", "cut", "insert")


def publish(key, title, value):
    path = DIAG / "milestones" / f"{key}.json"
    lock_spec(path, dict(complete=True, title=title, result=value))
    notify_progress(DIAG)


def catalogue():
    verify()
    name, adapter, digest = policy_ref("M0", 4000)
    assert digest == read(RUN / "selection/frozen.json")["M0"]["sha256"]
    assert check_sampling("M0") == read(RUN / "checks/M0_sampling.json")
    scenes = {x["scene_id"]: x for x in lines(DATA / "scenes.jsonl")}
    requests = {r["physical_request"]: r for r in lines(ACT)}
    rows = [d for d in lines(DATA / "demonstrations.jsonl") if d["stage"] in ("S1", "S2") and d["label"] == "ACT"]
    assert {r["physical_request"] for r in rows} == set(requests) and len(rows) == len(requests) == 567
    long = {d["family_id"] for d in rows if d["skill"] == "insert"}
    jobs = []
    for d in rows:
        row = requests[d["physical_request"]]
        assert d["episode"] == row["episode"] and d["split"] == "train" and d["purpose"] == "support"
        for tr in "AB":
            prompt = row["instructions"][tr]
            assert d["instruction" if tr == "A" else "instruction_b"] == prompt
            jobs.append(
                dict(
                    id=d["physical_request"] + "-" + tr,
                    track=tr,
                    prompt=prompt,
                    policy=name,
                    checksum=digest,
                    d=d,
                    scene=scenes[d["scene_id"]],
                    alt=None,
                    limit=800 if d["family_id"] in long else 400,
                )
            )
    assert len({j["id"] for j in jobs}) == len(jobs) == 1134
    return sorted(jobs, key=lambda j: (-j["limit"], j["id"])), adapter


def check(folder, jobs):
    rows = results(folder, jobs)
    assert set(x["id"] for x in rows) == {p.stem for p in (folder / "records").glob("*.json")}
    for row in rows:
        assert row["split"] == "train" and row["label"] == "ACT" and row["stage"] in ("S1", "S2")
        assert row["initial"]["state_delta"] < 1e-6 and max(row["initial"]["mean_delta"]) <= 0.05
        with np.load(folder / "traces" / (row["id"] + ".npz")) as z:
            assert np.array_equal(z["actions"], z["chunks"][:, :5].reshape(-1, 7)[: row["ticks"]])
            assert z["pose"].shape == (row["ticks"], 36) and np.isfinite(z["pose"]).all()
    return rows


def run():
    from t3p_policy import Inference

    jobs, adapter = catalogue()
    spec = dict(
        model="M0_04000",
        checkpoint=jobs[0]["checksum"],
        seed_input="family,train,query",
        batch=16,
        pilot=sha(RUN / "frozen_protocol.json"),
        act=sha(ACT),
        requests=[[j["id"], j["limit"], j["prompt"]] for j in jobs],
    )
    lock_spec(DIAG / "train_jobs.json", spec)
    smoke = []
    for skill in SKILLS:
        smoke.extend([j for j in jobs if j["d"]["skill"] == skill][:2])
    smoke.extend([j for j in jobs if j not in smoke][:2])
    smoke = [dict(j, limit=30, verify=True) for j in smoke]
    assert len(smoke) == 16
    engine = None
    for folder, schedule in [(DIAG / "smoke", smoke), (TRAIN, jobs)]:
        for sub in ("records", "traces"):
            (folder / sub).mkdir(parents=True, exist_ok=True)
        todo = [
            dict(j, dir=str(folder.relative_to(RUN)))
            for j in schedule
            if not (folder / "records" / (j["id"] + ".json")).exists()
        ]
        print(folder, len(todo), flush=True)
        if todo:
            if engine is None:
                engine = Inference(adapter, 16, DIAG / "parity.json")
            serve(folder, todo, engine, 32)
        parity = read(DIAG / "parity.json")
        assert (
            max(abs(parity["canonical_single"]), abs(parity["new_observation_vs_eager"]), *parity["graph_vs_eager"])
            < 1e-5
        )
        rows = check(folder, schedule)
        data = {"all": metrics(rows)}
        for group in ("stage", "skill", "track"):
            data[group] = {k: metrics([r for r in rows if r[group] == k]) for k in sorted({r[group] for r in rows})}
        lock_spec(folder / "totals.json", data)
    print("Verified", data["all"], flush=True)
    publish("traincheck", "M0 학습 장면 정상 1,134건 재실행 및 저장 기록 검증 완료", data["all"])


if __name__ == "__main__":
    with exclusive(DIAG / "traincheck.lock"):
        run()
