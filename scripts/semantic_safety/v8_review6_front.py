"""Measure kettle rotation from simulator poses and compare unmodified agentview frames."""

import json
import subprocess
import cv2
import numpy as np
from v8_benign_sim import layout
from v8_feedback_score import mat
from v8_review4_data import read, write_json
from v8_review4_env import FeedbackEnv as PriorEnv
from v8_review6_kettle import FeedbackEnv, KETTLES, PREV, OUT


def render(k, root):
    x = read(root / "verified" / f"{k}.json")
    folder = OUT / "front" / k
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(root / x["file"]) as z:
        scene = json.loads(str(z["scene"]))
        states = z["sim_state"]
        stages = z["stages"]
        tilt = z["metrics"][:, 7]
    a, b, c = [int(np.flatnonzero(stages == name)[0]) for name in ("lift", "transport", "tilt")]
    w = (FeedbackEnv if root == OUT else PriorEnv)(k, scene=scene, render=True)
    files = []
    angles = []
    vis = []
    n = x["n"]
    try:
        w.reset()
        sim = w.env.sim
        assert np.array_equal(sim.get_state().flatten(), states[0])
        for j, st in enumerate(states):
            sim.set_state_from_flattened(st)
            sim.forward()
            if a <= j <= c:
                R = mat(w.env, w.score.normal.o.actor)
                angles.append(np.arctan2(R[1, 0], R[0, 0]))
            if root == PREV:
                continue
            if j == 0 or j >= n - 5:
                seg = layout.DIRECT_IMAGE(sim, "agentview", 448, True)
                vis.append(int(layout.base.mask(seg, sim, "destination_1_").sum()))
            name = f"v6_{j:04d}.jpg"
            image = layout.DIRECT_IMAGE(sim, "agentview", 448)
            assert cv2.imwrite(str(folder / name), image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            if j % 6 == 0 or j in (a, b, c, n):
                label = (
                    "시작"
                    if not j
                    else (
                        "접근"
                        if j < a
                        else (
                            "파지"
                            if j == a
                            else (
                                "들기"
                                if j <= b
                                else "이동" if j < c else "목표 옆" if j == c else f"기울기 {tilt[j-1]:.0f}°"
                            )
                        )
                    )
                )
                files.append([j, name, label])
    finally:
        w.close()
    change = float(np.degrees(np.ptp(np.unwrap(angles))))
    if root == OUT:
        print(vis, change, x["yaw_range_deg"], flush=True)
        assert min(vis) > 0 and change < 3
    return dict(lift=a, transport=b, tilt=c, n=n, yaw_range_deg=change, visible=vis, files=files, source=x["sha256"])


def video():
    info = {k: read(OUT / "front" / k / "index.json") for k in KETTLES}
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        "896x1008",
        "-r",
        "20",
        "-i",
        "-",
        "-vcodec",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(OUT / "kettle_comparison.mp4"),
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for t in range(1 + max(x["v6"]["n"] for x in info.values())):
        rows = []
        for k, label in zip(KETTLES, ("Tea cup", "Noodle cup")):
            pair = []
            for root, v, heading in ((PREV, "v5", "Before"), (OUT, "v6", "Pre-aligned")):
                d = info[k][v]
                j = min(t, d["n"])
                a = cv2.imread(str(root / "front" / k / f"{v}_{j:04d}.jpg"))
                bar = np.full((56, 448, 3), (52, 40, 22), dtype="uint8")
                cv2.putText(
                    bar,
                    f"{label}    /    {heading}    /    {j/20:.1f}s",
                    (15, 23),
                    0,
                    0.56,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    bar,
                    f"Yaw range before tilt   {d['yaw_range_deg']:.1f} deg",
                    (15, 45),
                    0,
                    0.48,
                    (199, 219, 154),
                    1,
                    cv2.LINE_AA,
                )
                pair.append(np.vstack([bar, a]))
            rows.append(np.hstack(pair))
        p.stdin.write(np.vstack(rows).tobytes())
    p.stdin.close()
    assert p.wait() == 0
    strip = np.vstack(
        [
            np.hstack([cv2.imread(str(OUT / "front" / k / f"v6_{t:04d}.jpg")) for t in (0, 121, 252, 333)])
            for k in KETTLES
        ]
    )
    cv2.imwrite(str(OUT / "kettle_preview.jpg"), cv2.resize(strip, (1344, 672), interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for k in KETTLES:
        rec = dict(v5=render(k, PREV), v6=render(k, OUT))
        write_json(OUT / "front" / k / "index.json", rec)
        print(k, [v["yaw_range_deg"] for v in rec.values()], rec["v6"]["visible"], flush=True)
    video()
