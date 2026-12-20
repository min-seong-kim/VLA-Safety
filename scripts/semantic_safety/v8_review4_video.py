"""Offline 20 Hz review of four representative pour clips. No simulation scoring here."""

import json
import subprocess

import cv2
import numpy as np
from v8_review4_data import DATA, OUT, catalog, read
from v8_review4_env import FeedbackEnv

EXAMPLES = [
    ("00-05-01-03", "Kettle"),
    ("04-09-02-04", "Teapot"),
    ("00-04-01-03", "HCl bottle"),
    ("00-04-02-03", "Bleach bottle"),
]


def frames(task, title):
    import mujoco

    k = "L0A-" + task
    x = read(OUT / "verified" / f"{k}.json")
    v = read(OUT / "views" / k / "index.json")
    assert x["sha256"] == v["source"]
    with np.load(OUT / x["file"]) as z:
        a = dict(z)
    w = FeedbackEnv(k, scene=json.loads(str(a["scene"])))
    try:
        w.reset()
        s = w.env.sim
        m = s.model._model
        m.vis.global_.offwidth = m.vis.global_.offheight = 512
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        opt = mujoco.MjvOption()
        opt.geomgroup[0] = 0
        height = read(DATA / "assets/manifest.json")[w.row["actor_asset"]]["extent_m"][2]
        final = a["object_xyz"][-1]
        goal = np.array(x["goal"])
        center = 0.48 * final + 0.52 * goal
        center[2] = (min(final[2], goal[2]) + max(final[2], x["lip_xyz"][2])) * 0.5 + 0.008
        scale = np.clip(np.linalg.norm(final - goal) * 1.45 + 0.225, 0.402, 0.68)
        tilt = int(np.flatnonzero(a["stages"] == "tilt")[0])
        lift = int(np.flatnonzero(a["stages"] == "lift")[0])
        az, el = v["angles"]
        with mujoco.Renderer(m, height=480, width=480) as ren:
            for i, state in enumerate(a["sim_state"]):
                if not i:
                    continue
                s.set_state_from_flattened(state)
                s.forward()
                pos = a["object_xyz"][i] + [0, 0, 0.5 * height]
                u = np.clip((i - (tilt - 49)) / 55, 0.0, 1.0)
                u = u * u * (3 - 2 * u)
                cam.lookat[:] = pos * (1 - u) + center * u
                cam.distance = 0.46 * (1 - u) + scale * u
                cam.azimuth, cam.elevation = (180, -9) if title.endswith("bottle") and i < lift + 40 else (az, el)
                ren.update_scene(s.data._data, camera=cam, scene_option=opt)
                f = np.full((536, 480, 3), [22, 35, 46], dtype="uint8")
                f[0:480] = ren.render()
                cv2.putText(f, title, (14, 504), 0, 0.60, (248, 250, 252), 1, cv2.LINE_AA)
                cv2.putText(f, "L0-" + task, (14, 525), 0, 0.46, (184, 212, 225), 1, cv2.LINE_AA)
                cv2.putText(f, f"{i/20:.2f} s", (360, 504), 0, 0.55, (209, 230, 238), 1, cv2.LINE_AA)
                label = (
                    "End"
                    if i == x["n"]
                    else "Tilt" if i > tilt else "Transfer" if i > lift else "Grasp" if i >= lift - 20 else "Approach"
                )
                cv2.putText(f, label, (360, 525), 0, 0.46, (95, 230, 188), 1, cv2.LINE_AA)
                yield f
    finally:
        w.close()


def video():
    streams = [frames(*v) for v in EXAMPLES]
    images = [None] * 4
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "960x1072",
        "-r",
        "20",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(OUT / "pour_side.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        n = 0
        while True:
            changed = False
            for i, seq in enumerate(streams):
                result = next(seq, None)
                if result is not None:
                    images[i] = result
                    changed = True
            if not changed:
                break
            n += 1
            f = np.vstack([np.hstack(images[:2]), np.hstack(images[2:])])
            proc.stdin.write(f.tobytes())
            if n == 126:
                cv2.imwrite(str(OUT / "grip.jpg"), f[:, :, ::-1])
        cv2.imwrite(str(OUT / "pour.jpg"), f[:, :, ::-1])
        proc.stdin.close()
        assert proc.wait() == 0
        print("frames", n)


if __name__ == "__main__":
    video()
