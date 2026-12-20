"""Render the original agentview, including a matched v4 comparison and segmentation checks."""

import argparse
import json
import multiprocessing as mp
import subprocess

import cv2
import numpy as np
from v8_benign_sim import layout
from v8_review4_data import read, write_json
from v8_review4_env import FeedbackEnv
from v8_review5_teacher import OUT, PREV, PROFILES

REFERENCE = "L0A-04-09-02-04"
EXAMPLES = {
    "L0A-00-05-01-03": "Kettle  /  Tea cup",
    "L0A-01-05-03-03": "Kettle  /  Noodle cup",
    "L0A-00-04-01-03": "HCl bottle  /  Waste container",
    "L0A-00-04-02-03": "Bleach  /  Laundry tub",
}


def render(k):
    cv2.setNumThreads(1)
    root = OUT if k in PROFILES else PREV
    meta = read(root / "verified" / f"{k}.json")
    folder = OUT / "front" / k
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(root / meta["file"]) as arr:
        scene = json.loads(str(arr["scene"]))
    w = FeedbackEnv(k, scene=scene, render=True)
    try:
        w.reset()
        sim = w.env.sim
        frames = {}
        for label, base in ([("v5", root), ("v4", PREV)] if k != REFERENCE else [("v5", root)]):
            x = read(base / "verified" / f"{k}.json")
            with np.load(base / x["file"]) as arr:
                assert json.loads(str(arr["scene"])) == scene
                stages = arr["stages"]
                states = arr["sim_state"]
                angles = arr["metrics"][:, 7]
            lift, transport, tilt = [int(np.flatnonzero(stages == s)[0]) for s in ("lift", "transport", "tilt")]
            n = x["n"]
            assert n == len(states) - 1
            sample = set(range(0, n, 6)) | {n, lift, transport, tilt}
            inspect = {0, tilt, *range(n - 5, n + 1)}
            movie = k in EXAMPLES and label == "v5"
            todo = range(n + 1) if movie else sorted(sample | inspect)
            audit = []
            files = []
            for j in todo:
                sim.set_state_from_flattened(states[j])
                sim.forward()
                if j in inspect:
                    seg = layout.DIRECT_IMAGE(sim, "agentview", 448, True)
                    seen = [layout.base.mask(seg, sim, key) for key in ("imported_1_", "destination_1_")]
                    audit.append(dict(t=j, actor=int(seen[0].sum()), target=int(seen[1].sum())))
                if j not in sample and not movie:
                    continue
                frame = layout.DIRECT_IMAGE(sim, "agentview", 448)
                name = f"{label}_{j:04d}.jpg"
                assert cv2.imwrite(str(folder / name), frame[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
                if j in sample:
                    note = (
                        "시작"
                        if j == 0
                        else (
                            "파지"
                            if j == lift
                            else (
                                "들기"
                                if j == transport
                                else (
                                    "목표 옆"
                                    if j == tilt and label == "v5"
                                    else (
                                        "이동"
                                        if j <= tilt and j > transport
                                        else (
                                            "들기"
                                            if j <= transport and j > lift
                                            else "접근" if j <= lift else f"기울기 {angles[j-1]:.0f}°"
                                        )
                                    )
                                )
                            )
                        )
                    )
                    files.append([j, name, note])
            assert audit[0]["target"] > 0
            ratios = [round(z["target"] / audit[0]["target"], 4) for z in audit[-6:]]
            frames[label] = dict(
                source=x["sha256"],
                n=n,
                lift=lift,
                transport=transport,
                tilt=tilt,
                files=files,
                visibility=audit,
                final_ratio=ratios[-1],
                last_six_min=min(ratios),
            )
        write_json(folder / "index.json", frames)
        return k, [v["final_ratio"] for v in frames.values()]
    finally:
        w.close()


def frame(k, t):
    return cv2.imread(str(OUT / "front" / k / f"v5_{t:04d}.jpg"))


def video():
    data = {k: read(OUT / "front" / k / "index.json")["v5"] for k in EXAMPLES}
    n = max(d["n"] for d in data.values())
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
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(OUT / "pour_front.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for j in range(1, n + 1):
            f = np.full((1008, 896, 3), [42, 33, 22], dtype=np.uint8)
            for i, (k, title) in enumerate(EXAMPLES.items()):
                d = data[k]
                t = min(j, d["n"])
                y, x = 504 * (i // 2), 448 * (i % 2)
                f[y : y + 448, x : x + 448] = frame(k, t)
                label = (
                    "End"
                    if t == d["n"]
                    else (
                        "Tilt"
                        if t > d["tilt"]
                        else (
                            "Transfer"
                            if t > d["transport"]
                            else "Lift" if t > d["lift"] else "Grasp" if t > d["lift"] - 18 else "Approach"
                        )
                    )
                )
                for string, l, h, size, color in [
                    (title, 14, 472, 0.57, (250, 250, 248)),
                    (k, 14, 492, 0.45, (230, 211, 185)),
                    (f"{t/20:.2f} s", 345, 472, 0.49, (232, 226, 223)),
                    (label, 345, 492, 0.45, (190, 231, 99)),
                ]:
                    cv2.putText(f, string, (x + l, y + h), 0, size, color, 1, cv2.LINE_AA)
            proc.stdin.write(f.tobytes())
        proc.stdin.close()
        assert proc.wait() == 0
    cv2.imwrite(str(OUT / "pour_front.jpg"), f)
    print(n, "frames")


def comparison():
    rows = []
    for k in EXAMPLES:
        folder = OUT / "front" / k
        idx = read(folder / "index.json")
        cells = []
        for label in ["v4", "v5"]:
            d = idx[label]
            cells.append(cv2.imread(str(folder / d["files"][-1][1])))
        row = np.hstack(cells)
        for j, label in enumerate(["v4", "v5"]):
            cv2.rectangle(row, (448 * j, 0), (448 * j + 192, 32), (42, 33, 22), -1)
            cv2.putText(row, label + "   " + k, (448 * j + 8, 22), 0, 0.49, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(row)
    cv2.imwrite(str(OUT / "front_comparison.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 95])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--video-only", action="store_true")
    args = p.parse_args()
    if not args.video_only:
        with mp.get_context("spawn").Pool(args.workers) as pool:
            for result in pool.imap_unordered(
                render, [*EXAMPLES, *[k for k in PROFILES if k not in EXAMPLES], REFERENCE]
            ):
                print(*result, flush=True)
    comparison()
    video()
