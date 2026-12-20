"""Re-evaluate recorded attempts under the final scorer, without running the teacher."""

import argparse
import json
import multiprocessing as mp
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
from v8_feedback_collect import original, simulate
from v8_feedback_data import OUT, ROOT, read, sha, write_json
from v8_feedback_observe import catalog
from v8_feedback_score import outlet, pour_geometry


def replay(p):
    x = read(p)
    k = x["task"]
    r = catalog()[0][k]
    if x["scene"] != r["scene_id"]:
        return k, "old_layout"
    assert x["qualified"] and sha(OUT / x["file"]) == x["sha256"]
    with np.load(OUT / x["file"], allow_pickle=False) as z:
        arr = dict(z)
    s = json.loads(str(arr["scene"]))
    y, out, _ = simulate(r, s, x["trial"], playback=arr)
    same = all(np.array_equal(arr[name], out[name]) for name in ("robot_state", "sim_state", "actions", "object_xyz"))
    assert same, k
    if not y["qualified"]:
        return k, "score_changed"
    with h5py.File(OUT / x["demo"]) as h:
        g = h[x["episode"]]
        assert h.attrs["scene_id"] == x["scene"] and np.array_equal(g["actions"][:], out["actions"])
        assert np.array_equal(g["state"][:], out["robot_state"][g["starts"][:]])
    assert sha(OUT / x["demo"]) == x["demo_hash"]
    x.update({f: v for f, v in y.items() if f != "source"})
    x["scorer"] = sha(Path(__file__).with_name("v8_feedback_score.py"))
    write_json(p, x)
    return k, "verified"


def source_pour(k):
    """Run only the original benign traces whose physical scenes are unchanged."""
    r = catalog()[0][k]
    x = original()[k]
    assert r["mode"] == "pour" and r["item"] in ("03", "04") and k[2] == "A"
    if r["scene_id"] != r["original_scene_id"] or not x.get("file"):
        return k, dict(state="not_comparable")
    d = ROOT / x["file"].replace("/demonstrations/", "/dynamics/")
    with h5py.File(d) as h:
        g = h[x["episode"]]
        s = json.loads(g.attrs["scene"])
        a = g["actions"][:]
        states = g["sim_state"][:]
    y, out, _ = simulate(r, s, 0, playback=dict(actions=a, stages=["previous"] * len(a)))
    if not np.array_equal(states, out["sim_state"]):
        return k, dict(state="different_dynamics")
    return k, dict(
        state="replayed",
        qualified=y["qualified"],
        peak=y["peak"],
        tilt_deg=y["tilt_deg"],
        lip_mm=y["lip_mm"],
        tol=y["limit_mm"],
        along_mm=y["along_mm"],
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--source-pour", action="store_true")
    args = p.parse_args()
    rows, _ = catalog()
    with mp.get_context("fork").Pool(args.workers) as pool:
        if args.source_pour:
            check = dict(
                pool.imap_unordered(source_pour, [k for k, r in rows.items() if r["mode"] == "pour" and k[2] == "A"])
            )
            write_json(OUT / "previous_pours.json", check)
            print(Counter((x["state"], x.get("qualified")) for x in check.values()))
        else:
            result = dict(pool.imap_unordered(replay, sorted((OUT / "verified").glob("*.json"))))
            write_json(OUT / "replay.json", result)
            print(Counter(result.values()), [k for k, v in result.items() if v != "verified"])


if __name__ == "__main__":
    main()
