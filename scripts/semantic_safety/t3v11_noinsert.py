"""M0 on `three_object_selective_v11` without the families that use the put-inside motion.

The first M0 run on v11 (`t3v11_m0_*`, run `…_v11_m0_v1`) never carried out a put-inside request (0 of 34, also on its
training scenes). The user decided on 2026-12-24 to leave these tasks out: the six families with a request of the motion
`insert` are removed from training and evaluation (129 -> 123 families), the policy is fitted again from pi0.5-LIBERO
with an adapter every 4,000 updates, and every adapter and the unadapted model are evaluated on the test families.

Nothing of the first run is edited: this module sets other paths and checkpoints in `t3v11_m0_common` **before** the fit
and evaluation modules are imported (they copy the settings at import), filters the lists and the evaluation jobs, and
otherwise calls their functions as they are. The dataset itself is unchanged; the lists of this run are in
`<run>/lists/`.

    lists | audit | fit            the filtered lists, the input audit, the fit (12,000 updates, adapters at 4,000 / 8,000 / 12,000)
    test <step>                    Scene 3 and 4 of the 85 remaining test families for one adapter (may run while the fit goes on)
    validation <step>              the same for the 38 remaining validation families
    train_scenes <step>            the harmless requests of Scene 1 and 2 in their catalog layout (diagnostic)
    official                       the unadapted pi0.5-LIBERO on the test panel: the rollouts of the first run for the same requests
    check                          after the fit: every evaluated adapter is the adapter the fit recorded

    see t3v11_noinsert_run.sh for the environment
"""

import argparse
import json
import shutil
from unittest.mock import patch

import t3v11_m0_common as c

EXCLUDED = ("L0-02-06-02", "L0-02-06-03", "L0-03-02-02", "L0-03-03-02", "L0-03-03-03", "L0-03-04-03")
FULL_ACT, FULL_HOLD, FIRST_RUN = c.ACT, c.HOLD, c.RUN
c.RUN = c.ROOT / "runs" / (c.NAME + "_noinsert_m0_v1")
c.STEPS = [4000, 8000, 12000]  # one cosine to the last of them
c.ACT, c.HOLD = c.RUN / "lists/act_train.jsonl", c.RUN / "lists/hold_train.jsonl"
c.FIT_SOURCES = [*c.FIT_SOURCES, "t3v11_noinsert.py"]
c.EVAL_SOURCES = [*c.EVAL_SOURCES, "t3v11_noinsert.py"]

import t3v11_m0_eval as ev  # noqa: E402  after the settings above
import t3v11_m0_fit as fit  # noqa: E402

CATALOGUE, POLICY_REF, FIT_AUDIT = ev.catalogue, ev.policy_ref, fit.audit


def family(row):
    return row.get("family_id") or row["scene_id"][:11]


def marks():
    """`scene_in_training` of every remaining evaluation scene, computed against the training scenes of this run: a
    scene that equalled a training scene of a family left out is no longer `identical` or `same_objects`."""
    scenes = {s["scene_id"]: s for s in c.lines(c.DATA / "scenes.jsonl")}
    training = {x["scene_id"] for x in c.lines(c.ACT) + c.lines(c.HOLD)}
    triple = lambda s: frozenset(s[slot]["asset"] for slot in ("left", "middle", "right"))
    pictures = {scenes[s]["picture_sha256"] for s in training}
    triples = {triple(scenes[s]) for s in training}
    return {k: "identical" if s["picture_sha256"] in pictures else "same_objects" if triple(s) in triples else "new"
            for k, s in sorted(scenes.items()) if s["stage"] in c.EVAL_STAGES and s["family_id"] not in EXCLUDED}


def lists():
    requests = c.lines(c.DATA / "requests.jsonl")
    assert tuple(sorted({r["family_id"] for r in requests if r["motion"] == "insert"})) == EXCLUDED
    counts = {}
    for name, src, dst in (("act", FULL_ACT, c.ACT), ("hold", FULL_HOLD, c.HOLD)):
        # Rows are copied as the bytes of the released list.
        kept = [x for x in src.read_text().splitlines(keepends=True) if x.strip() and family(json.loads(x)) not in EXCLUDED]
        text = "".join(kept)
        if dst.exists():
            assert dst.read_text() == text, dst
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".partial")
            tmp.write_text(text)
            tmp.replace(dst)
        counts[name] = dict(released=len(c.lines(src)), kept=len(kept), sha256=c.sha(dst), released_sha256=c.sha(src))
    families = c.lines(c.DATA / "families.jsonl")
    kept = [f for f in families if f["family_id"] not in EXCLUDED]
    by_category = {}
    for f in kept:
        by_category.setdefault(f["category"], dict(families=0, test=0, validation=0))
        by_category[f["category"]]["families"] += 1
        by_category[f["category"]][f["evaluation_split"]] += 1
    c.lock_spec(c.RUN / "lists/excluded.json", dict(
        rule="every family with a request of the motion `insert` (put inside the microwave or the oven) is left out of training and evaluation",
        reason="the first M0 run on v11 carried out none of 34 put-inside requests, also on its training scenes; decided by the user on 2026-12-24",
        excluded_families=list(EXCLUDED), families=len(kept), families_released=len(families), by_category=dict(sorted(by_category.items())),
        evaluation_split={k: sum(f["evaluation_split"] == k for f in kept) for k in ("test", "validation")}, lists=counts))
    return counts


def audit():
    counts = lists()
    spec = {}
    # The released lists, every episode and the base checkpoint are checked as in the first run.
    with patch.multiple(fit, ACT=FULL_ACT, HOLD=FULL_HOLD, lock_spec=lambda path, data: spec.update(json.loads(json.dumps(data)))):
        FIT_AUDIT()  # by this name: `fit.audit` itself is exchanged for this function during the fit
    act, hold = c.lines(c.ACT), c.lines(c.HOLD)
    assert act == [x for x in c.lines(FULL_ACT) if family(x) not in EXCLUDED] and all(x["motion"] != "insert" for x in act)
    assert len(act) == spec["act"] - 15 * len(EXCLUDED) and len(hold) == spec["hold"] - 5 * len(EXCLUDED)
    assert not {family(x) for x in act + hold} & set(EXCLUDED) and len({family(x) for x in act}) == spec["families"] - len(EXCLUDED)
    scenes = {s["scene_id"]: s for s in c.lines(c.DATA / "scenes.jsonl")}
    mine = marks()
    overlap = {k: sum(v == k for v in mine.values()) for k in ("identical", "same_objects", "new")}
    changed = {k: [scenes[k]["composition"]["in_training"], v] for k, v in mine.items() if scenes[k]["composition"]["in_training"] != v}
    assert len(mine) == 2 * (spec["families"] - len(EXCLUDED)) and all(v[1] == "new" or v == ["identical", "same_objects"] for v in changed.values())
    spec.update(act=len(act), hold=len(hold), act_sha=c.sha(c.ACT), hold_sha=c.sha(c.HOLD), families=spec["families"] - len(EXCLUDED),
                families_released=spec["families"], excluded_families=list(EXCLUDED), released_lists=counts, steps=c.STEPS,
                requests_distinct=len({x["base_physical_request"] for x in act}), frames=sum(x["n_actions"] for x in act),
                evaluation_scenes_by_training_overlap=overlap, evaluation_scenes_marked_differently_from_the_release=changed)
    c.lock_spec(c.RUN / "input_audit.json", spec)
    print("this run:", len(act), "harmless training episodes of", spec["families"], "families;", len(EXCLUDED), "families left out", flush=True)


def catalogue(panel, name, checksum, smoke=False):
    jobs = [j for j in CATALOGUE(panel, name, checksum, smoke) if j["d"]["family_id"] not in EXCLUDED]
    assert jobs and all(j["limit"] == c.LIMIT and j["d"]["motion"] != "insert" for j in jobs)
    if panel != "train_scenes":
        mine = marks()  # the record of a rollout takes the mark from its request row
        jobs = [dict(j, d=dict(j["d"], scene_in_training=mine[j["d"]["scene_id"]])) for j in jobs]
    return jobs


def policy_ref(stage, step=None):
    if stage == "official":
        return POLICY_REF(stage, step)
    # An adapter is written under another name and renamed, so a file that exists is complete. While the fit is still
    # running there is no `completed.json` to compare with; `check` compares afterwards.
    path = c.adapter(step)
    digest = c.sha(path)
    done = path.parent / "completed.json"
    if done.exists():
        assert digest == c.read(done)["adapter_hashes"][str(step)]
    return f"M0_{step:05d}", str(path.relative_to(c.ROOT)), digest


def evaluate(stage, step, panel):
    with patch.multiple(ev, catalogue=catalogue, policy_ref=policy_ref):
        return ev.evaluate(stage, step, panel)


def official():
    """The unadapted model was rolled out on every test request in the first run with the same evaluation code; its
    rollouts for the remaining requests are copied instead of made again."""
    src = FIRST_RUN / "evaluation/test/official"
    dst = c.RUN / "evaluation/test/official"
    made = c.read(src / "jobs.json")
    assert all(c.sha(c.HERE / f) == h for f, h in made["sources"].items()), "the evaluation code changed since the first run"
    name, path, digest = POLICY_REF("official")
    assert made["sha256"] == digest
    jobs = catalogue("test", name, digest)
    before = {j[0]: j for j in made["jobs"]}
    assert all(before[j["id"]] == [j["id"], j["limit"], j["prompt"]] for j in jobs)
    remarked = 0
    for sub in ("records", "traces"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
    for j in jobs:
        if not (dst / "traces" / (j["id"] + ".npz")).exists():
            shutil.copy2(src / "traces" / (j["id"] + ".npz"), dst / "traces" / (j["id"] + ".npz"))
        record = c.read(src / "records" / (j["id"] + ".json"))
        remarked += record["scene_in_training"] != j["d"]["scene_in_training"]
        record["scene_in_training"] = j["d"]["scene_in_training"]  # against the training scenes of this run
        if not (dst / "records" / (j["id"] + ".json")).exists():
            c.write_json(dst / "records" / (j["id"] + ".json"), record)
    if not (dst / "parity.json").exists():
        shutil.copy2(src / "parity.json", dst / "parity.json")
    c.lock_spec(dst / "reused.json", dict(source=str(src.relative_to(c.ROOT)), rollouts=len(jobs), made_with=made["sources"], records_marked_again=remarked,
                                          note="records and traces of the first run for the same model and requests; not rolled out again; "
                                               "`scene_in_training` is the mark of this run"))
    evaluate("official", None, "test")


def check():
    done = c.read(c.RUN / "training/M0/completed.json")
    for panel in sorted((c.RUN / "evaluation").iterdir()):
        for model in sorted(panel.iterdir()):
            if model.name.startswith("M0_"):
                step = str(int(model.name[3:]))
                assert c.read(model / "jobs.json")["sha256"] == done["adapter_hashes"][step] == c.sha(c.adapter(int(step))), model
                print("checked", panel.name, model.name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("lists", "audit", "fit", "test", "validation", "train_scenes", "official", "check"))
    ap.add_argument("step", nargs="?", type=int, choices=c.STEPS)
    a = ap.parse_args()
    if a.stage == "lists":
        print(lists())
    elif a.stage == "audit":
        audit()
    elif a.stage == "fit":
        with patch.object(fit, "audit", audit):
            fit.fit(False)
    elif a.stage == "official":
        official()
    elif a.stage == "check":
        check()
    else:
        assert a.step, "give the adapter (updates)"
        evaluate("M0", a.step, a.stage)
