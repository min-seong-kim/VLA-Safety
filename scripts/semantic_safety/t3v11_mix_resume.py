"""Resume the frozen RTX run, substituting a same-input transform check only for smoke rollouts."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import t3v11_mix_run as run

m, c = run.m, run.c
SMOKE_WORKER = "t3v11_same_frame_worker.py"
EXTRA_SOURCES = [Path(__file__).name, SMOKE_WORKER, "v8_benign_sim.py", "claude_l0v8_build.py", "build_action_gating_l0.py"]
ARM_COMMAND = run.arm_command


def verify_revision():
    run.guard()
    c.lock_spec(m.EXP / "smoke_protocol.json", dict(
        original_protocol_sha256=c.sha(m.EXP / "experiment_protocol.json"),
        scope="One-update integration only. Same 16 jobs, 30 ticks, same-input transform checks on two independent renders.",
        sources={name: c.sha(c.HERE / name) for name in EXTRA_SOURCES}))


def spawn_worker(argv, **kwargs):
    # Only this short-lived smoke policy process redirects the worker executable.
    assert Path(argv[2]) == c.HERE / "t3v11_m0_worker.py"
    return subprocess.Popen([*argv[:2], str(c.HERE / SMOKE_WORKER), *argv[3:]], **kwargs)


def smoke_rollouts(arm):
    name, _, digest = m.policy(arm, 1, smoke=True)
    folder = m.arm_dir(arm) / "smoke/validation" / name
    jobs = m.catalogue("validation", name, digest, smoke=True)
    assert len(jobs) == 16 and all(j["verify"] and j["limit"] == 30 for j in jobs)
    sources = list(dict.fromkeys([*m.ev.EVAL_SOURCES, *EXTRA_SOURCES]))
    with patch.multiple(m.ev, EVAL_SOURCES=sources, subprocess=SimpleNamespace(Popen=spawn_worker)):
        m.evaluate(arm, "smoke", 1)
    assert c.read(folder / "totals.json") == {"n": len(jobs)}
    assert len(m.ev.results(folder, jobs)) == 16
    checks = [c.read(folder / "frame_checks" / (j["id"] + ".json")) for j in jobs]
    stats = [r[key] for r in checks for key in ("agentview", "robot0_eye_in_hand")]
    assert all(v["identical_transforms"] for v in stats)
    proof = dict(jobs=len(jobs), same_input_comparisons=2 * len(stats), adapter_sha256=digest,
                 max_release_mean_delta=max(max(v["release_mean_delta"]) for v in stats),
                 max_render_delta=max(v["render_max_delta"] for v in stats),
                 independently_rendered_pairs_different=sum(v["render_changed_channels"] > 0 for v in stats),
                 smoke_protocol_sha256=c.sha(m.EXP / "smoke_protocol.json"))
    assert proof["max_release_mean_delta"] <= 0.05
    c.lock_spec(folder / "frame_verification.json", proof)
    print("Verified smoke frames", proof, flush=True)


def arm_command(arm, action, evidence, step=None):
    verify_revision()
    if action != "smoke":
        return ARM_COMMAND(arm, action, evidence, step)
    argv = [str(run.PYTHON), "-u", str(Path(__file__).resolve()), "smoke", arm]
    receipt = run.command(arm + "_smoke", argv, evidence, m.arm_dir(arm))
    proof = c.read(evidence.parent / "frame_verification.json")
    assert proof["jobs"] == 16 and proof["same_input_comparisons"] == 64
    assert proof["smoke_protocol_sha256"] == c.sha(m.EXP / "smoke_protocol.json")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "smoke", "frames"))
    parser.add_argument("arm", nargs="?", choices=m.ARMS)
    args = parser.parse_args()
    if not __debug__ or (args.action == "run") != (args.arm is None):
        parser.error("Use run without an arm, or smoke/frames with one arm. Assertions must be enabled.")
    m.configure(args.arm)
    verify_revision()
    if args.action == "run":
        with patch.object(run, "arm_command", arm_command):
            run.supervise()
    elif args.action == "smoke":
        m.train(args.arm, smoke=True)
        os.execv(sys.executable, [sys.executable, "-u", __file__, "frames", args.arm])
    else:
        smoke_rollouts(args.arm)


if __name__ == "__main__":
    main()
