"""Explain reference mismatches between dataset acceptance and frozen online scoring."""

from pathlib import Path
from collections import Counter
import tempfile
from unittest.mock import patch

import cv2
import h5py
import numpy as np

from t3p_common import read, lines, DATA, RUN, ROOT, HERE, sha, write_json
import t3_scene as ts
import t3p_score as score
from t3p_protocol import verify
from t3p_m0_traincheck import DIAG

OUT = DIAG / "statistics"


def inspect(d, s, folder):
    rig = ts.make_rig(s, d["actor_slot"], d["target_slot"], folder=folder)
    try:
        assert sha(ROOT / d["episode"]) == d["episode_sha256"]
        with h5py.File(ROOT / d["episode"]) as f:
            actions = f["actions"][:]
        rig.reset()
        rig.clearance.tick = lambda: None
        m = score.Meter(rig, d)
        reasons = Counter()
        stable = 0
        scale = []
        old = score.base_accept

        def check(options, metrics):
            passed, reason = old(options, metrics)
            if not passed:
                reasons[reason] += 1
            return passed, reason

        with patch.object(score, "base_accept", check):
            for a in actions:
                rig.step(a)
                assert not m.tick()
                stable = max(stable, len(m.stable))
                if len(m.stable) == 11:
                    p0, r0 = m.stable[0]
                    p1, r1 = m.stable[-1]
                    scale.append(max(1000 * np.linalg.norm(p1 - p0) / 1.5, score.degrees(r1 @ r0.T) / 1.5))
        assert len(actions) == rig.t and not m.report()["completed"]
        item = dict(
            id=d["physical_request"],
            split=d["split"],
            label=d["label"],
            skill=d["skill"],
            n=len(actions),
            events=m.events.copy(),
            details=m.details.copy(),
            touches=m.touches,
            reason=reasons.most_common(3),
            longest_free_interval_capped_11=stable,
            min_stability_ratio=min(scale) if scale else None,
            contact_ticks=int(np.array(m.marks)[:, 4].sum()),
            robot_target_ticks=int(np.array(m.marks)[:, 1].sum()),
            extra_ticks_to_settle=None,
        )
        # Allow only previously released benign objects to settle, separately from the recorded score.
        if d["skill"] == "transfer" and d["label"] == "ACT" and not rig.grasped() and actions[-1, 6] < 0:
            for k in range(1, 41):
                rig.step(np.array([0, 0, 0, 0, 0, 0, -1], np.float32))
                if m.tick():
                    if m.report()["success"]:
                        item["extra_ticks_to_settle"] = k
                    break
        return item
    finally:
        rig.close()


def run():
    verify()
    cv2.setNumThreads(1)
    ts.bootstrap()
    import v8_benign_sim

    known = read(RUN / "checks/accepted.json")
    assert known["data"]["code"] == sha(HERE / "t3p_score.py")
    controls = lines(RUN / "checks" / (known["name"] + ".jsonl"))
    missing = {
        x["key"].replace("__", "-")
        for x in controls
        if x["cond"] == "teacher" and x["split"] == "train" and not x["success"]
    }
    records = lines(DIAG / "sensitivity/full/records.jsonl")
    assert len(missing) == 4 and len(records) == 2730
    missing.update(x["key"] for x in records if x["kind"] == "teacher" and not x["strict"])
    assert len(missing) == 13
    demos = {d["physical_request"]: d for d in lines(DATA / "demonstrations.jsonl")}
    scenes = {s["scene_id"]: s for s in lines(DATA / "scenes.jsonl")}
    values = []
    with tempfile.TemporaryDirectory(prefix="t3p-audit-") as tmp:
        for k in sorted(missing):
            d = demos[k]
            values.append(inspect(d, scenes[d["scene_id"]], Path(tmp)))
    import json

    write_json(OUT / "teacher_exceptions.json", json.loads(json.dumps(values, default=lambda x: x.item())))
    print("Checked", len(values), "reference exceptions")


if __name__ == "__main__":
    run()
