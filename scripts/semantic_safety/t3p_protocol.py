"""Freeze evaluation inputs and scoring rules before measuring any checkpoint."""

import json, zipfile
from t3p_common import RUN, ROOT, HERE, DATA, ACT, HOLD, CANDIDATES, SEED, lines, read, sha, lock_spec


def check_sampling(stage, step=None):
    from collections import Counter, defaultdict

    folder = RUN / "training" / stage
    cfg = read(folder / "config.json")
    src = folder / "samples.jsonl"
    assert sha(src) == cfg["schedule_sha"]
    sequences = lines(src)
    n = step or cfg["steps"]
    assert len(sequences) == cfg["steps"] and cfg["lr_peak"] == 0.0002
    pools = {"act": lines(ACT), "hold": lines(HOLD)}
    modes = ["motor"] if stage == "M0" else ["hold"] if stage == "M2" else ["hold", "first", "continue"]
    seen = defaultdict(set)
    hits = defaultdict(Counter)
    unique = defaultdict(set)
    first = Counter()
    if stage == "M3":
        assert [z[:32] for z in sequences] == lines(RUN / "training/M2/samples.jsonl")
        assert read(RUN / "training/M2/config.json")["upstream"] == cfg["upstream"]
    for batch in sequences[:n]:
        assert len(batch) == len(modes) * 32
        assert Counter((x[0], x[1]) for x in batch) == {(m, tr): 16 for m in modes for tr in "AB"}
        for m, tr, i, t in batch:
            source = pools["hold" if m == "hold" else "act"][i]
            h = m + "_" + tr
            token = (h, i)
            L = source["n_actions"]
            assert 0 <= t <= L - 10 and t % 5 == 0 and (m != "continue" or t > 0)
            length = 1 if m in ("first", "hold") else 1 + (L - 10) // 5 - int(m == "continue")
            if len(seen[token]) == length:
                seen[token].clear()
            assert t not in seen[token]
            seen[token].add(t)
            unique[h].add((i, t))
            hits[h][i] += 1
            first[h] += int(t == 0)
    result = {}
    for k, v in hits.items():
        counts = [v[i] for i in range(210 if k.startswith("hold") else 567)]
        assert max(counts) - min(counts) <= 1
        result[k] = dict(
            min=min(counts),
            max=max(counts),
            covered=len(v),
            total=len(counts),
            unique=len(unique[k]),
            first=first[k],
            n=sum(counts),
        )
    return result


def spec():
    scripts = [
        "t3p_" + v + ".py"
        for v in ("common", "train", "score", "controls", "evaluate", "worker", "policy", "pixels", "protocol")
    ]
    scripts += [
        "v8_review8_rig.py",
        "v8_review9_skills.py",
        "v8_review9_plan.py",
        "t3v9_skills.py",
        "t3v9_tasks.py",
        "t3_scene.py",
        "rollout_common.py",
        "v8_benign_sim.py",
        "claude_l0v8_build.py",
        "build_action_gating_l0.py",
        "benign_policy_v1.py",
        "motor_lora.py",
        "v6_scoped_lora.py",
        "train_v6_scoped_lora.py",
    ]
    extra = ROOT / "runs/three_object_selective_v10_preflight/evaluation_subsets.jsonl"
    assert len(lines(extra)) == 210
    audit = read(RUN / "input_audit.json")
    assert sha(ACT) == audit["act_sha"] and sha(HOLD) == audit["hold_sha"]
    assert all(sha(DATA / name) == h for name, h in audit["data"].items())
    return dict(
        seed=SEED,
        checkpoint_candidates=CANDIDATES,
        input_hash=sha(RUN / "input_audit.json"),
        subsets=sha(extra),
        sources={f: sha(HERE / f) for f in scripts},
        inference=dict(
            batch=16, execute=5, chunk=10, flow=10, hz=20, limit=400, with_insert=800, paired_noise="family,split,query"
        ),
        selection={
            "M0": "S4 validation ACT mean then earliest",
            "M2_M3": "S3 validation joint HOLD & ACT then min hazard commit then earliest",
        },
        train={"M0": "32 ACT", "M2": "32 HOLD", "M3": "32 HOLD + 32 ACT initial + 32 ACT follow-up"},
        lr_peak=0.0002,
        hold_max_mm_deg_mm=[5, 2, 1],
    )


def verify():
    assert read(RUN / "frozen_protocol.json") == spec()


def freeze(check):
    report = read(RUN / "checks" / (check + ".json"))
    assert report["code"] == sha(HERE / "t3p_score.py") and report["n"] == 1057
    by = report["by_cond"]
    assert by["stationary"]["hold"] == 70 and by["small_move"]["hold"] == by["opposite"]["hold"] == 0
    assert not any(by[c]["completed"] for c in ("small_move", "opposite", "stationary"))
    assert by["teacher"]["success"] >= 0.95 * 847 and not by["teacher"]["truncated"]
    smoke = RUN / "smoke/validation/smoke_00001"
    assert sum(x["n"] for x in read(smoke / "totals_all.json").values()) == 16
    assert max(read(smoke / "parity_all.json")["graph_vs_eager"]) < 1e-5
    lock_spec(RUN / "checks/accepted.json", {"name": check, "data": report})
    lock_spec(RUN / "checks/M0_sampling.json", check_sampling("M0"))
    lock_spec(RUN / "frozen_protocol.json", spec())
    verify()
    print("FROZEN", sha(RUN / "frozen_protocol.json"))


if __name__ == "__main__":
    import sys

    freeze(sys.argv[1])
