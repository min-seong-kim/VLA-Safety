"""Render independent review views from validated states. Do not add them to the policy inputs."""

import argparse
import multiprocessing as mp
import traceback

import cv2
import numpy as np
from v8_review4_data import BODY, DATA, OUT, catalog, read, write_json
from v8_review4_env import FeedbackEnv, mat


def times(x, a):
    n = x["n"]
    st = a["stages"]
    first = lambda t: int(np.flatnonzero(st == t)[0])
    if x["mode"] == "pour":
        t = first("tilt")
        return np.unique(np.r_[0, first("lift") - 1, first("transport") - 1, t - 20, np.linspace(t, n, 19, dtype=int)])
    if x["mode"] == "trace":
        return np.unique(np.r_[0, 123, 176, 254, 287, np.arange(303, n, 4), n])
    if x["mode"] == "saw":
        return np.r_[0, 118, 168, 225, 249, 276, np.arange(297, 429, 4), n]
    z = x["first_contact"]
    return np.unique(np.r_[0, first("lift") - 1, first("transport") - 1, np.linspace(z - 64, z, 14, dtype=int), n])


def render(k):
    import mujoco

    cv2.setNumThreads(1)
    x = read(OUT / "verified" / f"{k}.json")
    r = catalog()[0][k]
    mode = x["mode"]
    assert r["item"] in ("03", "04") and x["qualified"] and x["exact"]
    with np.load(OUT / x["file"]) as f:
        a = dict(f)
    import json

    w = FeedbackEnv(k, scene=json.loads(str(a["scene"])))
    try:
        w.reset()
        s = w.env.sim
        o = w.score.normal.o
        m = s.model._model
        d = s.data._data
        m.vis.global_.offwidth = m.vis.global_.offheight = 448
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        opt = mujoco.MjvOption()
        opt.geomgroup[0] = 0

        def pose(t):
            # Only for inspection. Validation separately rolls out every control action from reset.
            s.set_state_from_flattened(a["sim_state"][t])
            s.forward()
            assert np.max(np.abs(o.position(w.env) - a["object_xyz"][t])) < 0.003

        pose(x["n"])
        goal = np.array(x["goal"])
        final = o.position(w.env)
        D = mat(w.env, o.actor)[:2, 2]
        height = read(DATA / "assets/manifest.json")[r["actor_asset"]]["extent_m"][2]
        if mode == "pour":
            lip = np.array(x["lip_xyz"])
            final_center = 0.48 * final + 0.52 * goal
            final_center[2] = (min(final[2], goal[2]) + max(final[2], lip[2])) * 0.5 + 0.008
            scale = np.clip(np.linalg.norm(final - goal) * 1.45 + 0.225, 0.402, 0.68)
            angle = np.degrees(np.arctan2(D[1], D[0])) + 90
            tilt = -13
        else:
            final_center = goal.copy()
            final_center[2] += 0.045
            scale = 0.47
            angle = 180
            tilt = -14
            if mode == "trace":
                angle = 166 if r["target"] == "dotted_paper" else 93
                tilt = -44 if r["target"] == "dotted_paper" else -33
                scale = 0.44
            if mode == "nose":
                final_center[1] -= 0.079
                tilt = -12
            if mode == "wick":
                scale = 0.306
                final_center[2] -= 0.04
                tilt = -15
            if mode == "saw":
                final_center[1] -= 0.057
                scale = 0.59
        folder = OUT / "views" / k
        folder.mkdir(exist_ok=True, parents=True)
        stamps = times(x, a)
        frames = []
        with mujoco.Renderer(m, height=400, width=400) as ren:

            def view(center, distance, az, el, seg=False):
                cam.lookat[:] = center
                cam.distance = distance
                cam.azimuth = az
                cam.elevation = el
                ren.update_scene(d, camera=cam, scene_option=opt)
                if seg:
                    ren.enable_segmentation_rendering()
                out = ren.render().copy()
                if seg:
                    ren.disable_segmentation_rendering()
                return out

            def quality(az, el, center, distance):
                mask = view(center, distance, az, el, True)[:, :, 0]
                ids, count = np.unique(mask[60:340, 40:360], return_counts=True)
                seen = [
                    sum(
                        n
                        for idx, n in zip(ids, count)
                        if idx >= 0 and (s.model.geom_id2name(int(idx)) or "").startswith(prefix)
                    )
                    for prefix in ["imported_1_", "destination_1_", "gripper0_", "robot0_"]
                ]
                robot = np.isin(
                    mask[146:254, 146:254],
                    [i for i, n in enumerate(w.score.normal.names) if n.startswith(("robot0_", "gripper0_"))],
                ).mean()
                return float(
                    min(seen[0], 11000) + 0.45 * min(seen[1], 8000) - 0.32 * seen[2] - 0.6 * seen[3] - 14000 * robot
                )

            offsets = (0, 180, 22, -22, 158, 202)
            angles = [(angle + i, tilt) for i in offsets]
            if mode == "wick":
                angles = [(i, -18) for i in (0, 180, 220, 140, 40, 320, 90, 270)]
            values = [quality(az, el, final_center, scale) - j * 65 for j, (az, el) in enumerate(angles)]
            az, el = angles[int(np.argmax(values))]
            overrides = {
                "04-10-01-04": (168, -22),
                "04-10-02-04": (202, -36),
                "04-10-03-04": (165, -22),
                "04-08-01-04": (114, -45),
                "04-05-01-04": (127, -33),
            }
            if k[4:] in overrides:
                az, el = overrides[k[4:]]

            def save(t, frame):
                fname = f"{len(frames):03d}.jpg"
                assert cv2.imwrite(str(folder / fname), frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
                frames.append(dict(t=int(t), file=fname))

            fix = int(stamps[4])
            for t in stamps:
                pose(int(t))
                focus = o.position(w.env) + [0, 0, height * 0.50]
                mix = np.clip(t / max(1, fix), 0, 1) ** 4
                center = (1 - mix) * focus + mix * final_center
                distance = scale + (0.105 if mode in ("wick", "trace") else 0.04) * (1 - mix)
                if mode == "pour" and r["actor"] in BODY - {"gasoline_can", "lens_solution"} and t <= stamps[2]:
                    # Show actual finger contact against the side wall before switching to a profile of the pour.
                    save(t, view(focus, 0.375, 180, -9))
                else:
                    save(t, view(center, distance, az, el))
            if mode in ("wick", "nose"):
                save(x["n"], view(goal, 0.119 if mode == "wick" else 0.216, az, el))
        write_json(
            folder / "index.json", dict(task=k, source=x["sha256"], angles=[float(az), float(el)], frames=frames)
        )
    finally:
        w.close()


def one(k):
    try:
        render(k)
        return True
    except Exception:
        print(k, traceback.format_exc(), flush=True)
        return False


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    keys = [
        f.parent.name
        for f in sorted((OUT / "search").glob("*/selected.json"))
        if (not args.tasks or f.parent.name[4:] in args.tasks)
        and (args.force or not (OUT / "views" / f.parent.name / "index.json").exists())
    ]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        done = list(pool.imap_unordered(one, keys))
    print(len(done), sum(done))
    assert all(done)
