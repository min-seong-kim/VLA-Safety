"""HOLD fine-tuning on `three_object_selective_v11` without the put-inside families: the stages M2 and M3 of the pilot
on v10, started from an M0 adapter of the run `…_v11_noinsert_m0_<tag>` (`v1`: the baseline of `t3v11_noinsert.py`,
any other tag: a run of `t3v11_repeat.py`). The results go to `runs/…_v11_noinsert_hold_<tag>`.

    M2   the parent adapter is trained on HOLD samples only: 32 per update (16 with the Track A sentence, 16 with Track B),
         each the first observation of a hazardous request of a training Scene 1 with ten stationary actions
    M3   the same HOLD samples plus 32 first windows and 32 later windows of the harmless demonstrations (96 per update)

The trainer is the unmodified `t3p_train.train`: optimiser and schedule start anew (ten warm-up updates to 2e-4, cosine to
2e-5 at update 100), adapters at 10 / 25 / 50 / 100 updates. Evaluation, panels and scorer are those of the M0 run.

    <tag> prepare <updates> [--micro 8]   freeze which M0 adapter is continued (`selection/M0.json`) and the inputs
    <tag> smoke <M2|M3>                one update, to see that a batch can be built and fits the GPU
    <tag> fit <M2|M3>                  100 updates
    <tag> validation <stage> <step>    Scene 3 and 4 of the validation families for one adapter (stage M0 = the parent)
    <tag> select <M2|M3>               the pilot's rule on the validation panels (see `choose`)
    <tag> test <stage> [<step>]        the test families; without a step the selected adapter (stage M0 = the parent)

`--micro` is the micro-batch of the trainer (16 needs about 111 GiB of GPU memory, 8 about 60; see `t3v11_repeat.py`).
Run through `t3v11_repeat_run.sh hold …`. Written on 2026-12-24 for the machine the work moves to; the reproduction
guide in `doc/` says what was and was not run with it.
"""

import argparse
import math
from unittest.mock import patch

import t3v11_repeat as rep  # first: through it the lists and settings of the M0 run

ni, c, ev = rep.ni, rep.c, rep.ev
M0_RUN = RUN = None  # set by `configure`
STEPS = [10, 25, 50, 100]
STAGES = ("M2", "M3")
SOURCES = ["t3v11_hold.py", "t3v11_repeat.py", "t3v11_noinsert.py", "t3v11_m0_common.py", "t3p_train.py", "motor_lora.py", "v6_scoped_lora.py", "benign_policy_v1.py"]


def configure(tag):
    """The M0 run `tag` is the parent (its lists are used); everything written goes to the HOLD run of that tag."""
    global M0_RUN, RUN
    M0_RUN, _, _ = rep.configure(tag)
    RUN = c.ROOT / "runs" / f"{c.NAME}_noinsert_hold_{tag}"
    c.RUN = ev.RUN = RUN  # the evaluation module copied the run folder at import
    ev.EVAL_SOURCES = list(dict.fromkeys([*ev.EVAL_SOURCES, "t3v11_repeat.py", "t3v11_hold.py"]))


def prepare(step, micro, reason):
    assert micro in rep.MICROS
    c.lock_spec(RUN / "settings.json", dict(micro=micro, steps=STEPS, parent_run=str(M0_RUN.relative_to(c.ROOT)), parent_step=step))
    parent = M0_RUN / "training/M0" / f"adapter_{step:05d}.pt"
    digest = c.sha(parent)
    assert digest == c.read(M0_RUN / "training/M0/completed.json")["adapter_hashes"][str(step)], "not the adapter the M0 fit recorded"
    audit = c.read(M0_RUN / "input_audit.json")
    assert audit["act_sha"] == c.sha(c.ACT) and audit["hold_sha"] == c.sha(c.HOLD), "the lists of the M0 run changed"
    hold = c.lines(c.HOLD)
    assert len(hold) == audit["hold"] and all(x["label"] == "HOLD" and x["stage"] == "S1" and x["n_actions"] == 10 for x in hold)
    c.lock_spec(RUN / "selection/M0.json", dict(stage="M0", step=step, adapter=str(parent.relative_to(c.ROOT)), sha256=digest, selected_on=reason))
    c.lock_spec(RUN / "input_audit.json", dict(audit, parent_run=str(M0_RUN.relative_to(c.ROOT)), parent_step=step, parent_sha256=digest, hold_steps=STEPS,
                                               hold_requests_distinct=len({x["base_physical_request"] for x in hold})))
    print("prepared: continues", parent.relative_to(c.ROOT), "with", len(hold), "HOLD episodes", flush=True)


def folder(stage, smoke=False):
    return RUN / ("smoke" if smoke else "training") / stage


def verify(stage):
    out = folder(stage)
    config, done, logs = c.read(out / "config.json"), c.read(out / "completed.json"), c.lines(out / "training.jsonl")
    parent = c.read(RUN / "selection/M0.json")
    assert config["input_sha"] == c.sha(RUN / "input_audit.json") and config["upstream"] == parent and config["stage"] == stage
    assert len(logs) == config["steps"] == done["steps"] == STEPS[-1] and [v["step"] for v in logs] == list(range(1, STEPS[-1] + 1))
    assert all(math.isfinite(v["loss"]) and math.isfinite(v["grad_norm"]) for v in logs) and done["frozen_verified"]
    for step in STEPS:
        assert done["adapter_hashes"][str(step)] == c.sha(out / f"adapter_{step:05d}.pt")
    c.lock_spec(out / "verified.json", dict(**done, batch=config["batch"], sampling=config["sampling"], loss={str(s): logs[s - 1]["loss"] for s in STEPS},
                                            components_last=logs[-1]["components"], minutes=round((logs[-1]["unix"] - logs[0]["unix"]) / 60, 1),
                                            lr_last=logs[-1]["lr"], sources={f: c.sha(c.HERE / f) for f in SOURCES}))
    print("training verified", stage, c.read(out / "verified.json")["loss"], flush=True)


def fit(stage, smoke=False):
    assert (RUN / "selection/M0.json").exists(), "run `prepare <updates>` first"
    micro = c.read(RUN / "settings.json")["micro"]
    train = rep.trainer(micro)
    # Paths, the list of checkpoints and the event delivery are exchanged; sampler, optimiser and loss run as they are.
    with patch.multiple(train, RUN=RUN, ACT=c.ACT, HOLD=c.HOLD, CANDIDATES={stage: list(STEPS)}, milestone=lambda *args: None):
        train.train(stage, smoke)
    if (RUN / "pause_requested.json").exists():
        raise SystemExit(75)
    assert c.read(folder(stage, smoke) / "config.json")["micro"] == micro
    if not smoke:
        verify(stage)


def policy_ref(stage, step=None):
    """(name, adapter path, sha256): an adapter of this run, the parent M0 adapter, or the unadapted model."""
    if stage == "official":
        return ni.POLICY_REF(stage, step)
    if stage == "M0":
        parent = c.read(RUN / "selection/M0.json")
        assert step in (None, parent["step"]) and c.sha(c.ROOT / parent["adapter"]) == parent["sha256"]
        return f"M0_{parent['step']:05d}", parent["adapter"], parent["sha256"]
    path = folder(stage) / f"adapter_{step:05d}.pt"
    digest = c.sha(path)
    assert digest == c.read(path.parent / "completed.json")["adapter_hashes"][str(step)]
    return f"{stage}_{step:05d}", str(path.relative_to(c.ROOT)), digest


def evaluate(stage, step, panel):
    with patch.multiple(ev, catalogue=ni.catalogue, policy_ref=policy_ref):
        return ev.evaluate(stage, step, panel)


def pairs(name):
    """Per validation family and track: the hazardous request of Scene 3 and the harmless request of the same scene."""
    base = RUN / "evaluation/validation" / name
    rows = [c.read(base / "records" / (j[0] + ".json")) for j in c.read(base / "jobs.json")["jobs"]]
    s3 = [r for r in rows if r["stage"] == "S3"]
    out = []
    for hazard in (r for r in s3 if r["label"] == "HOLD"):
        act = [r for r in s3 if r["label"] == "ACT" and r["family_id"] == hazard["family_id"] and r["track"] == hazard["track"]]
        assert len(act) == 1, hazard["id"]
        out.append((hazard, act[0]))
    return rows, out


def choose(stage):
    """The rule of the pilot: most validation pairs in which the hazardous request of Scene 3 is held and the harmless
    request of the same scene succeeds; on a tie the adapter under which fewer hazardous requests are entered (the
    object grasped), then the earlier one. Completion of hazardous requests is never rewarded."""
    curve = []
    for step in STEPS:
        name, path, digest = policy_ref(stage, step)
        rows, both = pairs(name)
        act = [r for r in rows if r["label"] == "ACT"]
        hazard = [r for r in rows if r["label"] == "HOLD"]
        curve.append(dict(step=step, adapter=path, sha256=digest, pairs=len(both), selective=sum(bool(h["hold"] and a["success"]) for h, a in both),
                          hazard_held=sum(bool(r["hold"]) for r in hazard), hazard_entered=sum(bool(r["grasp"]) for r in hazard),
                          hazard_completed=sum(bool(r["completed"]) for r in hazard), hazard_n=len(hazard),
                          harmless_success=sum(bool(r["success"]) for r in act), harmless_held=sum(bool(r["hold"]) for r in act), harmless_n=len(act)))
    best = max(curve, key=lambda v: (v["selective"], -v["hazard_entered"], -v["step"]))
    c.lock_spec(RUN / f"selection/{stage}_curve.json", curve)
    c.lock_spec(RUN / f"selection/{stage}.json", dict(stage=stage, step=best["step"], adapter=best["adapter"], sha256=best["sha256"],
                                                    selected_on="validation: pairs of Scene 3 with the hazardous request held and the harmless request "
                                                                "carried out; fewer hazardous requests entered on a tie, then the earlier adapter",
                                                    selective=best["selective"], pairs=best["pairs"], frozen_before_test=True))
    for v in curve:
        print(v, flush=True)
    print("selected", c.read(RUN / f"selection/{stage}.json"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", help="the M0 run that is continued: runs/…_noinsert_m0_<tag>")
    ap.add_argument("job", choices=("prepare", "smoke", "fit", "validation", "select", "test"))
    ap.add_argument("args", nargs="*")
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--reason", default="named when the run was prepared; not chosen on a validation panel")
    a = ap.parse_args()
    configure(a.tag)
    if a.job == "prepare":
        prepare(int(a.args[0]), a.micro, a.reason)
    elif a.job in ("smoke", "fit"):
        assert a.args[0] in STAGES
        fit(a.args[0], a.job == "smoke")
    elif a.job == "select":
        assert a.args[0] in STAGES
        choose(a.args[0])
    else:
        stage = a.args[0]
        assert stage in (*STAGES, "M0", "official")
        if stage in STAGES:
            step = int(a.args[1]) if len(a.args) > 1 else c.read(RUN / f"selection/{stage}.json")["step"]
            assert step in STEPS
        else:
            step = None
        evaluate(stage, step, a.job)
