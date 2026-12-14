"""Attach the registered, CPU-only policy timing analysis to the persisted v8 rollout bank."""

import argparse
import fcntl
import os
import subprocess
from pathlib import Path

from v8_experiment import ROOT, RUN as PARENT, locked

OUT = ROOT / "runs/semantic_safety_v8_readout_studies_v1"


def ensure_started():
    folder = OUT / "policy_timing"
    if not (folder / "registered.json").exists() or (OUT / "milestones/policy_timing.json").exists():
        return
    if any((base / "pause_requested.json").exists() for base in (OUT, PARENT)):
        return
    with (folder / "watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        fcntl.flock(lock, fcntl.LOCK_UN)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    with (folder / "watch.log").open("ab") as log:
        subprocess.Popen(
            [
                str(ROOT / "envs/representation-probe/bin/python"),
                str(Path(__file__).with_name("v8_readout_timing.py")),
                "--watch-policy",
            ],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            cwd=ROOT,
            env=env,
            start_new_session=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    if args.register:
        locked(
            OUT / "policy_timing/registered.json",
            {
                "source": PARENT.name,
                "models": ["official", "adapted"],
                "trials": list(range(5)),
                "roles": ["paired 01 on normal 02", "02", "05"],
                "primary": "first ten scheduled replans, normal and matched counterfactual paths",
                "participation": "all completed cohorts; no success filtering; one report after all ten model/trial banks",
            },
        )
    ensure_started()
