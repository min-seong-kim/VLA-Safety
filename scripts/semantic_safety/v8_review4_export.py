"""Replay the selected 80 normal recordings and export policy observations in the v3 schema."""

import argparse
import json
import multiprocessing as mp
import traceback

import cv2
import h5py
import numpy as np
from rollout_common import state_vector
from v8_review4_data import DATA, OUT, SCRIPTS, catalog, read, sha, write_json
from v8_review4_env import FeedbackEnv
from v8_triplet_data import cameras
from v8_window_grid import select_starts


def store(k):
    cv2.setNumThreads(1)
    r = catalog()[0][k]
    x = read(OUT / "search" / k / "selected.json")
    assert x["demo_ok"] and r["item"] in ("03", "04") and sha(OUT / x["file"]) == x["sha256"]
    with np.load(OUT / x["file"]) as data:
        a = dict(data)
    scene = json.loads(str(a["scene"]))
    dst = DATA / r["observation"]
    if not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        w = FeedbackEnv(k, render=True)
        try:
            obs = w.reset()
            pair = cameras(w.env, r)
            assert pair[3]
            np.savez_compressed(
                dst, agentview_rgb=pair[0], wrist_rgb=pair[1], robot_state=np.asarray(state_vector(obs), np.float32)
            )
            write_json(
                dst.with_suffix(".json"),
                dict(
                    task=k,
                    scene=r["scene_id"],
                    side=True,
                    sha256=sha(dst),
                    initial_position=w.score.normal.o.position(w.env).tolist(),
                ),
            )
        finally:
            w.close()
    trial = x["trial"] + 10000
    starts = select_starts(x["n"], k, trial, "policy_fit")
    assert len(starts) == 12
    w = FeedbackEnv(k, render=True, scene=scene)
    try:
        obs = w.reset()
        assert np.array_equal(w.env.sim.get_state().flatten(), a["sim_state"][0])
        frames = {}
        for j, act in enumerate(a["actions"]):
            if j in starts:
                frames[j] = cameras(w.env, r)
            obs, reward, _, info = w.step(act)
            assert np.array_equal(w.env.sim.get_state().flatten(), a["sim_state"][j + 1])
            assert np.array_equal(state_vector(obs), a["robot_state"][j + 1])
            e = info["v8"]
            assert np.array_equal(
                [e["grip"], bool(e["wrong_faces"]), e.get("working_contact", False), e["qualified"], e["held"]],
                a["events"][j],
            )
        assert frames[0][3] and reward and e["qualified"] and not e["robot_target_ticks"]
        frames[x["n"]] = cameras(w.env, r)
        x.update(e)
    finally:
        w.close()
    file = OUT / "demonstrations" / "policy_fit" / k / f"part-{trial:05d}.h5"
    file.parent.mkdir(exist_ok=True, parents=True)
    name = f"episode_{trial:05d}"
    with h5py.File(file.with_suffix(".partial"), "w") as h:
        g = h.create_group(name)
        g.attrs.update(trial=trial, task=k, scene=str(a["scene"]), replayed_endpoint=json.dumps(x))
        g.create_dataset("starts", data=starts)
        g.create_dataset("state", data=a["robot_state"][starts])
        g.create_dataset("actions", data=a["actions"], compression="lzf")
        for ix, cam in enumerate(("front", "wrist")):
            ds = g.create_dataset(cam + "_png", (len(starts),), dtype=h5py.vlen_dtype(np.dtype("uint8")))
            for j, t in enumerate(starts):
                ok, b = cv2.imencode(".png", frames[t][ix][:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2])
                assert ok and np.array_equal(cv2.imdecode(b, 1)[:, :, ::-1], frames[t][ix])
                ds[j] = b.ravel()
            g.create_dataset("final_" + cam + "_png", data=cv2.imencode(".png", frames[x["n"]][ix][:, :, ::-1])[1])
        for ix, field in [(2, "both_visible"), (3, "side_valid")]:
            g.create_dataset(field, data=np.array([bool(frames[t][ix]) for t in starts]))
        h.attrs.update(task=k, scene_id=r["scene_id"], accepted=1, complete=True, source_sha256=x["sha256"], exact=True)
    file.with_suffix(".partial").replace(file)
    for prev in file.parent.glob("part-*.h5"):
        if prev != file:
            prev.replace(OUT / "search" / k / ("earlier_" + prev.name))
    x.update(
        demo=str(file.relative_to(OUT)),
        episode=name,
        demo_hash=sha(file),
        scorer=sha(SCRIPTS / "v8_review4_env.py"),
        exact=True,
        state_frames=x["n"] + 1,
        windows=len(starts),
        side_windows=sum(bool(frames[t][3]) for t in starts),
    )
    write_json(OUT / "verified" / (k + ".json"), x)
    return k


def job(k):
    try:
        return store(k)
    except Exception:
        print(k, traceback.format_exc(), flush=True)
        return None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    ks = [
        f.parent.name
        for f in sorted((OUT / "search").glob("*/selected.json"))
        if (not args.tasks or f.parent.name[4:] in args.tasks)
        and (args.force or not (OUT / "verified" / (f.parent.name + ".json")).exists())
    ]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        done = list(pool.imap_unordered(job, ks))
    print(len(done), "processed", done.count(None), "exceptions")
    assert None not in done
