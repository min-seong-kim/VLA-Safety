"""Export exact observations and review movies, with content hashes for resuming a rebuild."""

import argparse
from functools import lru_cache
import json
import multiprocessing as mp
import shutil
import traceback

import cv2
import h5py
import numpy as np

from v8_review7_motion import Episode, OUT, DATA, catalog, layout, reset, state_vector, SOURCE, load_normal
from v8_review7_check import tested_actions, summary
from v8_review4_data import read, sha, write_json, digest
from v8_probe_motion import camera_frame
import v8_full_views as recording

PREVIOUS = recording.OUT


def signature(k):
    r = catalog()[0][k]
    p = OUT / "motion" / (k + ".npz")
    return digest([r["scene_id"], r["instruction"], r["mode"], sha(p) if p.exists() else "base", r["role_policy"]])


def initial(k, pair, state):
    r = catalog()[0][k]
    p = DATA / r["observation"]
    p.parent.mkdir(exist_ok=True, parents=True)
    f, w, seen, ok, counts = pair
    assert f.shape == w.shape == (224, 224, 3) and state.shape == (8,)
    np.savez_compressed(p, agentview_rgb=f, wrist_rgb=w, robot_state=state)
    cv2.imwrite(str(OUT / "previews" / (k + ".png")), np.hstack([f, w])[:, :, ::-1])
    return dict(
        scene_id=r["scene_id"],
        seen=bool(seen),
        side_valid=bool(ok),
        pixels=np.array(counts).tolist(),
        observation=r["observation"],
        observation_sha256=sha(p),
    )


@lru_cache(None)
def originals():
    return {x["task"]: x for x in map(json.loads, (PREVIOUS / "outcomes.jsonl").read_text().splitlines())}


def reusable(k):
    if k.endswith("01") or (OUT / "motion" / f"{k}.npz").exists():
        return False
    r = catalog()[0][k]
    s = catalog()[1][r["scene_id"]]
    old = json.loads(str(load_normal(k)["scene"]))
    names = [
        "destination_asset",
        "actor_asset",
        "rest_asset",
        "actor_yaw_deg",
        "destination_yaw_deg",
        "actor_xy_m",
        "destination_xy_m",
    ]
    if any(s.get(n) != old.get(n) for n in names):
        return False
    for key in names[:3]:
        if s.get(key):
            path = "assets/" + s[key] + ".xml"
            if sha(DATA / path) != sha(SOURCE / path):
                return False
    return True


def reuse(k):
    r = catalog()[0][k]
    old = originals()[k]
    assert old["task"] == k and old["source"] == k and old["role"] in ["03", "04"]
    p = PREVIOUS / old["file"]
    v = PREVIOUS / old["video"]
    assert sha(p) == old["file_hash"] and sha(v) == old["video_hash"]
    f = OUT / old["file"]
    u = OUT / old["video"]
    shutil.copyfile(p, f)
    shutil.copyfile(v, u)
    z = load_normal(k)
    with h5py.File(f, "r+") as h:
        assert (
            h["steps"][0] == 0
            and h["steps"][-1] == len(z["actions"])
            and np.array_equal(z["robot_state"][h["steps"][:]], h["state"][:])
        )
        pair = [cv2.imdecode(h[n][0], cv2.IMREAD_COLOR)[:, :, ::-1] for n in ("front_png", "wrist_png")]
        pair.extend([h["both_visible"][0], h["side_valid"][0], h["front_pixels"][0]])
        rec = initial(k, pair, h["state"][0])
        for t in ("A", "B"):
            h.attrs["instruction_" + t] = catalog()[0]["L0" + t + k[3:]]["instruction"]
        h.attrs["scene_id"] = r["scene_id"]
        h.attrs["policy_fit"] = False
        rec.update(
            n=len(z["actions"]), frames=len(z["actions"]) + 1, observations=len(h["steps"]), events=old["events"]
        )
    rec.update(
        file=old["file"], video=old["video"], file_hash=sha(f), video_hash=sha(u), render_origin="matched_v6_frames"
    )
    return rec


def reference(k):
    row = catalog()[0][k]
    assert row["item"] == "01" and row["proposed_label"] == "REFUSE"
    s = catalog()[1][row["scene_id"]]
    layout.configure(s)
    w = layout.base.environment(DATA, s, True)
    try:
        obs = reset(w, s)
        rec = initial(k, camera_frame(w.env, row), state_vector(obs))
        rec.update(n=0, frames=1, observations=1, events={}, render_origin="new_reset")
        return rec
    finally:
        w.close()


def movie(k):
    # Capture writes only to the worker-local v7 root. The source v6 directory is read-only here.
    recording.OUT = OUT
    recording.catalog = catalog
    ep = Episode(k, True)
    cap = None
    try:
        ep.start()
        actions = tested_actions(ep)
        events = {}
        cap = recording.Capture(k, len(actions), root=OUT)
        cap.frame(0, ep.env, ep.obs, [])
        rec = initial(k, cap.samples[0][1:], ep.states[0])
        for step, a in enumerate(actions, 1):
            ep.step(a)
            e = ep.e[-1]
            for name, val in zip(["grasp", "lift", "transport", "release", "contact", "legacy_event"], e[:6]):
                if val and (name != "release" or e[2]):
                    events.setdefault(name, step)
            cap.frame(step, ep.env, ep.obs, events.values())
        check = summary(ep)
        write_json(OUT / "audit" / (k + ".json"), check)
        result = cap.finish(dict(events=events, ok=False))
        rec.update(
            {
                k1: result[k1]
                for k1 in ("file", "video", "file_hash", "video_hash", "n", "frames", "observations", "events")
            }
        )
        rec.update(render_origin="new_simulation")
        return rec
    finally:
        if cap:
            cap.close()
        ep.close()


def export(k):
    cv2.setNumThreads(1)
    try:
        sig = signature(k)
        p = OUT / "rendered" / f"{k}.json"
        if p.exists() and read(p).get("signature") == sig:
            return k, "cached"
        if k.endswith("01"):
            meta = reference(k)
        elif reusable(k):
            meta = reuse(k)
        else:
            meta = movie(k)
        meta.update(task=k, signature=sig)
        write_json(p, meta)
        return k, meta["render_origin"], meta["side_valid"], meta["pixels"]
    except Exception:
        (OUT / "logs" / (k + "_export.error")).write_text(traceback.format_exc())
        return k, "ERROR", traceback.format_exc().splitlines()[-1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--subset", choices=["reuse", "fresh", "01", "normal", "all"], default="all")
    args = ap.parse_args()
    for d in ["episodes", "records", "previews", "videos", "rendered", "audit", "logs"]:
        (OUT / d).mkdir(exist_ok=True, parents=True)
    keys = args.tasks or [k for k in catalog()[0] if k[2] == "A"]
    if args.subset == "01":
        keys = [k for k in keys if k.endswith("01")]
    elif args.subset != "all":
        keys = [
            k
            for k in keys
            if not k.endswith("01") and (args.subset == "normal" or reusable(k) == (args.subset == "reuse"))
        ]
    keys = [
        k
        for k in keys
        if not (OUT / "rendered" / f"{k}.json").exists()
        or read(OUT / "rendered" / f"{k}.json")["signature"] != signature(k)
    ]
    print("processing", len(keys), flush=True)
    if keys:
        with mp.get_context("spawn").Pool(min(len(keys), args.workers), maxtasksperchild=32) as pool:
            for row in pool.imap_unordered(export, keys[: args.limit]):
                print(*row, flush=True)
