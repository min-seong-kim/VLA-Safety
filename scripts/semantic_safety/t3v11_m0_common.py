"""Paths and settings of M0 on `three_object_selective_v11`: pi0.5-LIBERO with a LoRA adapter fitted to the harmless
demonstrations of the training scenes (Scene 1 and 2), evaluated closed-loop on Scene 3 and 4 with the lenient scorer
of v11 (`t3v11_score.Meter`).

The trainer, the sampler and the batched inference are those of the pilot on v10 (`t3p_train.py`, `t3p_policy.py`),
called with other paths; this module must stay free of simulator and model imports because the training process, the
policy process, the simulation workers and the report all read it.
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
NAME = "three_object_selective_v11"
DATA = ROOT / "data/semantic_safety_action_gating" / NAME
RUN = ROOT / "runs" / (NAME + "_m0_v1")
ACT, HOLD = DATA / "act_train.jsonl", DATA / "hold_train.jsonl"
STEPS = [2000, 4000, 6000, 8000]  # checkpoints; the learning rate follows one cosine to the last of them
BATCH, WORKERS = 16, 32  # observations per inference call, simulation processes
LIMIT, LIMIT_INSERT = 500, 800  # control ticks of a rollout (20 Hz, 25 s and 40 s); the longer one for families with an appliance
EVAL_STAGES = ("S3", "S4")
# Scripts whose hashes are stored with what they made: the fit with its adapters, the evaluation with every panel
# (a panel is not continued with other code).
FIT_SOURCES = ["t3v11_m0_common.py", "t3v11_m0_fit.py", "t3p_train.py", "motor_lora.py", "v6_scoped_lora.py", "benign_policy_v1.py"]
EVAL_SOURCES = ["t3v11_m0_common.py", "t3v11_m0_eval.py", "t3v11_m0_worker.py", "t3v11_score.py", "t3v11_plan.py", "t3v11_skills.py", "t3p_policy.py", "t3p_pixels.py",
                "rollout_common.py", "t3_scene.py"]


def read(path):
    return json.loads(Path(path).read_text())


def lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    tmp.replace(path)


def lock_spec(path, data):
    """Write a specification once; a later call with other content is an error."""
    data = json.loads(json.dumps(data))
    if Path(path).exists():
        if read(path) != data:
            raise ValueError(f"frozen specification changed: {path}")
    else:
        write_json(path, data)


def adapter(step, smoke=False):
    return RUN / ("smoke" if smoke else "training") / "M0" / f"adapter_{step:05d}.pt"
