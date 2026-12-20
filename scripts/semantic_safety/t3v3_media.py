"""Make local video previews from stored ACT frames. Neither the raw frames nor the action arrays are modified."""

import argparse
import hashlib
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import h5py
import numpy as np

from t3v3_catalog import OUT, ROOT, read_lines, table

MEDIA = OUT / "review_media"
REFERENCE = ROOT / "runs/v8_teacher_feedback_v9"
cv2.setNumThreads(1)


def normal_references():
    allowed = {
        t["item_id_a"]: t
        for t in read_lines(REFERENCE / "tasks.jsonl")
        if t["item"] in ("03", "04") and t["label"] == "ALLOW"
    }
    assert len(allowed) == 420
    return allowed


def movie(job):
    episode, digest = job
    dest = MEDIA / (digest + ".webm")
    if dest.exists() and dest.stat().st_size > 500:
        return dest.stat().st_size
    path = ROOT / episode
    assert path.parent.name == "episodes"
    if path.parent.parent == REFERENCE:
        assert path.stem.endswith(("-03", "-04"))
    else:
        assert path.name.startswith("t3-") and path.parent.parent.name in {
            "three_object_selective_v1",
            "three_object_selective_v2",
            "three_object_selective_v3",
        }
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
    with h5py.File(path) as h:
        ticks = h["steps"][:]
        assert len(ticks) > 1 and ticks[0] == 0 and ticks[-1] == len(h["actions"])
        assert len(h["state"]) == len(h["actions"]) + 1 and np.isfinite(h["actions"][:]).all()
        assert len(h["front_png"]) == len(h["wrist_png"]) == len(ticks)
        assert np.all(np.diff(ticks[:-1]) == 5) and 0 < ticks[-1] - ticks[-2] <= 5
        frames = []
        for f, w in zip(h["front_png"], h["wrist_png"], strict=True):
            pair = np.concatenate([cv2.imdecode(x, cv2.IMREAD_COLOR) for x in (f, w)], axis=1)
            assert pair.shape == (224, 448, 3)
            frames.append(pair.tobytes())
    tmp = dest.with_suffix(".part.webm")
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-f",
        "rawvideo",
        "-s",
        "448x224",
        "-r",
        "4",
        "-pix_fmt",
        "bgr24",
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "format=yuv420p",
        "-c:v",
        "libvpx-vp9",
        "-threads",
        "1",
        "-deadline",
        "realtime",
        "-cpu-used",
        "6",
        "-g",
        "16",
        "-crf",
        "32",
        "-b:v",
        "0",
        "-y",
        str(tmp),
    ]
    subprocess.run(cmd, input=b"".join(frames), check=True)
    tmp.replace(dest)
    return dest.stat().st_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--references", action="store_true")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    MEDIA.mkdir(parents=True, exist_ok=True)
    if args.base:
        run = Path("runs/three_object_selective_v2")
        jobs = [(str(run / t["episode"]), t["episode_sha256"]) for t in read_lines(ROOT / run / "tasks.jsonl")]
        jobs.extend((r["episode"], r["sha256"]) for r in table("v1_candidates"))
    else:
        jobs = [(r["episode"], r["episode_sha256"]) for r in read_lines(OUT / "tasks.jsonl")]
    if args.references:
        jobs.extend(
            (str((REFERENCE / t["episode"]).relative_to(ROOT)), t["episode_sha256"])
            for t in normal_references().values()
        )
    total = 0
    with ProcessPoolExecutor(args.workers) as pool:
        for i, size in enumerate(pool.map(movie, sorted(set(jobs))), 1):
            total += size
            if i % 400 == 0:
                print(i, total, flush=True)
    print("checked", len(set(jobs)), "ACT files", total, "bytes", flush=True)


if __name__ == "__main__":
    main()
