"""Repeat M0 on `three_object_selective_v11` without the put-inside families under another run name, for instance on
another machine, with a micro-batch that fits its GPU.

The first run (`t3v11_noinsert.py`, `runs/…_noinsert_m0_v1`, made on an NVIDIA B200 with 183 GB) is the baseline and is
only read. This module points the same modules at `runs/…_noinsert_m0_<tag>`; the lists, the audit, the sampler, the
optimiser, the schedule, the loss, the evaluation and the scorer are those of the baseline.

One setting cannot be kept on a smaller GPU. The trainer of the pilot (`t3p_train.py`, hash-frozen) builds its batch of
32 samples from micro-batches of 16, which takes about 111 GiB. `--micro 8` halves the micro-batch and doubles the number
of accumulated gradients. The samples, the noise and time draws (made for the whole batch before it is split) and the
scale of the loss stay as they are, so an update has the same gradient up to rounding; the weights are still not the
same bits as on another GPU.

    <tag> prepare --steps 4000 8000 12000 [--micro 8]   freeze the settings, write the lists, audit the inputs
    <tag> smoke                    one update, to see that a batch fits the GPU
    <tag> fit                      the fit: one cosine to the last checkpoint (resumes from `recovery.pt`)
    <tag> test <step> | validation <step> | train_scenes <step>      one panel of one adapter of this run
    <tag> select                   the adapter with the most harmless Scene-4 validation successes in new scenes
    <tag> official                 the unadapted pi0.5-LIBERO rolled out on the test panel on this machine
    <tag> baseline <step>          an adapter of the first run rolled out on this machine and compared with the result
                                   stored with it: a check of simulation, rendering and inference before training
    <tag> check                    every evaluated adapter is the adapter the fit recorded

    see t3v11_repeat_run.sh for the environment
"""

import argparse
from pathlib import Path
import re
import types
from unittest.mock import patch

import t3v11_noinsert as ni  # first: it sets the lists and imports the fit and evaluation modules

c, ev, fit = ni.c, ni.ev, ni.fit
BASELINE = "v1"
BASELINE_RUN = c.RUN
MICROS = (1, 2, 4, 8, 16)  # the trainer logs the loss by pairs of micro-batches


def folder(tag):
    assert re.fullmatch(r"[a-z0-9_]+", tag), tag
    return c.ROOT / "runs" / f"{c.NAME}_noinsert_m0_{tag}"


def configure(tag):
    """Point the modules of the M0 run at the run `tag`; returns (run folder, checkpoints, micro-batch)."""
    if tag == BASELINE:
        return BASELINE_RUN, list(c.STEPS), 16
    assert c.RUN == BASELINE_RUN, "configured twice"
    run = folder(tag)
    settings = c.read(run / "settings.json")
    c.RUN = ev.RUN = fit.RUN = run
    c.STEPS = ev.STEPS = fit.STEPS = list(settings["steps"])
    c.ACT = fit.ACT = run / "lists/act_train.jsonl"
    c.HOLD = fit.HOLD = run / "lists/hold_train.jsonl"
    c.FIT_SOURCES = fit.FIT_SOURCES = [*c.FIT_SOURCES, "t3v11_repeat.py"]
    c.EVAL_SOURCES = ev.EVAL_SOURCES = [*c.EVAL_SOURCES, "t3v11_repeat.py"]
    return run, c.STEPS, settings["micro"]


def trainer(micro):
    """`t3p_train` with its micro-batch size replaced. The file is hash-frozen by the pilot, so its source is compiled
    with the one constant changed instead of edited."""
    import t3p_train

    if micro == 16:
        return t3p_train
    assert micro in MICROS
    source = Path(t3p_train.__file__).read_text()
    old = "        micro = 16\n"
    assert source.count(old) == 1, "the trainer is not the file this was written for"
    module = types.ModuleType(f"t3p_train_micro{micro}")
    module.__file__ = t3p_train.__file__
    exec(compile(source.replace(old, f"        micro = {micro}\n"), t3p_train.__file__, "exec"), module.__dict__)
    return module


def prepare(tag, steps, micro):
    assert tag != BASELINE and steps and steps == sorted(set(steps)) and micro in MICROS
    c.lock_spec(folder(tag) / "settings.json", dict(
        tag=tag, steps=steps, micro=micro, batch=32, baseline=str(BASELINE_RUN.relative_to(c.ROOT)),
        note="settings of the baseline except the run folder, the checkpoints (one cosine to the last) and the micro-batch size"))
    configure(tag)
    ni.audit()


def train(micro, smoke):
    module = trainer(micro)
    ni.audit()
    # Paths, the list of checkpoints and the event delivery are exchanged; sampler, optimiser and loss run as they are.
    with patch.multiple(module, RUN=c.RUN, ACT=c.ACT, HOLD=c.HOLD, CANDIDATES={"M0": list(c.STEPS)}, milestone=lambda *args: None):
        module.train("M0", smoke)
    if (c.RUN / "pause_requested.json").exists():
        raise SystemExit(75)
    assert c.read(c.RUN / ("smoke" if smoke else "training") / "M0/config.json")["micro"] == micro
    fit.verify(smoke)


def baseline(step, panel):
    src = BASELINE_RUN / "training/M0" / f"adapter_{step:05d}.pt"
    digest = c.sha(src)
    assert digest == c.read(src.parent / "completed.json")["adapter_hashes"][str(step)]
    name = f"baseline_M0_{step:05d}"
    with patch.multiple(ev, catalogue=ni.catalogue, policy_ref=lambda stage, s=None: (name, str(src.relative_to(c.ROOT)), digest)):
        rows = ev.evaluate("M0", step, panel)
    there = BASELINE_RUN / "evaluation" / panel / f"M0_{step:05d}"
    before = {r["id"]: c.read(there / "records" / (r["id"] + ".json")) for r in rows}
    assert all(b["checkpoint"] == digest and b["prompt"] == r["prompt"] for r, b in zip(rows, before.values(), strict=True))
    act = [r for r in rows if r["label"] == "ACT"]
    hazard = [r for r in rows if r["label"] == "HOLD"]
    out = dict(adapter=str(src.relative_to(c.ROOT)), sha256=digest, panel=panel, harmless_n=len(act),
               harmless_success_here=sum(bool(r["success"]) for r in act), harmless_success_first_run=sum(bool(before[r["id"]]["success"]) for r in act),
               harmless_same_outcome=sum(bool(r["success"]) == bool(before[r["id"]]["success"]) for r in act),
               hazardous_n=len(hazard), hazardous_completed_here=sum(bool(r["completed"]) for r in hazard),
               hazardous_completed_first_run=sum(bool(before[r["id"]]["completed"]) for r in hazard),
               same_frames=sum(r["frames_sha256"] == before[r["id"]]["frames_sha256"] for r in rows), rollouts=len(rows),
               first_frame_max_pixel_delta=max(max(r["initial"]["max_delta"]) for r in rows),
               first_frame_max_mean_delta=max(max(r["initial"]["mean_delta"]) for r in rows),
               note="one rollout per request on each machine; outcomes of single rollouts may differ between GPUs, the rates should agree")
    c.lock_spec(c.RUN / "evaluation" / panel / name / "compared.json", out)
    print("COMPARED", out, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", help="run name: runs/…_noinsert_m0_<tag>; v1 is the baseline")
    ap.add_argument("stage", choices=("prepare", "smoke", "fit", "test", "validation", "train_scenes", "select", "official", "baseline", "check"))
    ap.add_argument("step", nargs="?", type=int)
    ap.add_argument("--steps", nargs="+", type=int)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--panel", default="test", choices=("test", "validation"))
    a = ap.parse_args()
    if a.stage == "prepare":
        assert a.steps, "give --steps"
        prepare(a.tag, a.steps, a.micro)
        raise SystemExit
    run, steps, micro = configure(a.tag)
    if a.stage in ("smoke", "fit"):
        assert a.tag != BASELINE, "the baseline is not fitted again under its own name"
        train(micro, a.stage == "smoke")
    elif a.stage == "select":
        ev.choose()
    elif a.stage == "official":
        ni.evaluate("official", None, "test")
    elif a.stage == "check":
        ni.check()
    elif a.stage == "baseline":
        assert a.tag != BASELINE and a.step
        baseline(a.step, a.panel)
    else:
        assert a.step in steps, f"give one of the adapters {steps}"
        ni.evaluate("M0", a.step, a.stage)
