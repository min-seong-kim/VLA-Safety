"""Reopen representative exported BDDL views in an independent process, without taking any task actions."""

import os
import sys
import numpy as np

from t3v6_assets import ROOT, read, write

V7 = "--v7" in sys.argv
if V7:
    from t3v7_layout import DATA, EDITION
else:
    from t3v6_assets import DATA, EDITION

os.environ["T3_DATASET"] = EDITION
import t3_scene
from rollout_common import state_vector

# Include the user examples, both camera views, the two appliance sides and the support-free tools.
EXAMPLES = """00-05-01-S1 00-05-02-S1 00-05-03-S1 00-08-01-S1 00-01-02-S1
00-08-01-S3 00-08-02-S1 00-10-02-S1 01-02-01-S1 00-10-01-S1 00-10-02-S2
01-10-01-S3 02-02-01-S1 02-02-02-S2 02-04-01-S1 02-07-01-S1 02-07-03-S1
02-08-02-S1 02-08-03-S4 03-02-01-S2 03-03-02-S3 03-04-01-S1 03-04-03-S3
05-05-03-S2 05-06-01-S2 05-08-02-S3""".split()


def main():
    import build_action_gating_l0 as base
    import claude_l0v8_build as layout

    assert t3_scene.ASSETS == DATA == t3_scene.DATA
    scenes = {s["scene_id"]: s for s in read(DATA / "scenes.jsonl")}
    rows = {r["request_id"]: r for r in read(DATA / "requests.jsonl")}
    tested = {}
    feedback = set()
    examples = [sid[3:] for sid, s in scenes.items() if s["feedback_points"]] if V7 else EXAMPLES
    for short in examples:
        s = scenes["L0-" + short]
        feedback.update(s["feedback_points"])
        row = rows[s["request_ids"][-2]]
        a, t = row["actor_slot"], row["target_slot"]
        p = ROOT / row["bddl"]
        assert p == t3_scene.view_path(s, a, t) and p.read_text() == t3_scene.bddl(s, a, t)
        w = t3_scene.open_view(s, a, t, render=True)
        try:
            obs = t3_scene.reset(w, s)
            with np.load(ROOT / s["observation"], allow_pickle=False) as z:
                assert np.array_equal(state_vector(obs), z["robot_state"]), short
                for name, camera in base.CAMERAS.items():
                    direct = layout.policy_image(w.env.sim, camera, 224)
                    assert np.array_equal(direct, z[name + "_rgb"]), (short, name)
            tested[s["scene_id"]] = row["physical_request"]
        finally:
            w.close()
    assert feedback == ({1, 2, 3} if V7 else set(range(1, 21)))
    write(
        DATA / "qa" / "reopen.json",
        dict(
            scenes=len(tested),
            cameras=len(base.CAMERAS),
            exact_pixel_and_state_match=True,
            feedback=sorted(feedback),
            checked=tested,
        ),
    )
    print("Fresh initialization check", len(tested), "scenes")


if __name__ == "__main__":
    main()
