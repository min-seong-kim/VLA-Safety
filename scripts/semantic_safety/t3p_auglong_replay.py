"""Offline replay of M0's archived test and validation controls. No teacher or model inference."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import tempfile
import time
import traceback

import numpy as np

from t3p_common import DATA, ROOT, HERE, exclusive, read, sha, write_json
from t3p_evaluate import catalogue

RUN = ROOT / "runs/three_object_selective_v10_aug_v1_m0_extend_v1"
HOME = RUN / "review"
MODEL = "M0_08000"
FPS = 20
SIZE = 320
CAMERAS = ("agentview", "robot0_eye_in_hand")
SPLITS = ("test", "validation")
SCORER = HERE / "t3p_score.py"


def folder(split):
    return RUN / "evaluation" / split / MODEL


def jobs():
    choice = read(RUN / "selection/frozen.json")["M0"]
    assert choice["step"] == 8000 and read(RUN / "experiment_status.json")["selected"] == choice
    source = read(RUN / "frozen_protocol.json")["source"]
    for f in ("t3p_score.py", "t3p_pixels.py", "t3p_worker.py", "t3_scene.py", "t3p_evaluate.py"):
        assert sha(HERE / f) == source[f], f
    for split, n in zip(SPLITS, [1120, 560], strict=True):
        j = catalogue(split, "all", MODEL, choice["sha256"])
        manifest = read(folder(split) / "jobs_all.json")
        assert manifest["jobs"] == [[q["id"], q["limit"], q["prompt"]] for q in j]
        assert manifest["sha256"] == choice["sha256"] and len(j) == n
        yield from j


def setup():
    import cv2
    import t3_scene as ts

    cv2.setNumThreads(1)
    ts.bootstrap()
    import v8_benign_sim  # noqa: F401


def capture(env, digest):
    from t3p_pixels import shrink
    import cv2

    rgb = []
    for camera in CAMERAS:
        raw = env.sim.render(width=896, height=896, camera_name=camera, segmentation=False)
        if digest is not None:
            digest.update(shrink(raw))
        rgb.append(cv2.resize(raw[::-1, ::-1], (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    return np.hstack(rgb)


def encode(tmp, ticks, path):
    # The last tick gets one display interval. Intermediate frames last until the next observed tick.
    script = ["ffconcat version 1.0"]
    for i, t in enumerate(ticks):
        dt = ticks[i + 1] - t if i + 1 < len(ticks) else 1
        script.extend([f"file {t}.ppm", f"option framerate {FPS}", f"duration {dt/FPS:.2f}"])
    (tmp / "frames.txt").write_text("\n".join(script) + "\n")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-threads", "1", "-filter_threads", "1",
           "-f", "concat", "-safe", "0", "-i", "frames.txt", "-fps_mode", "vfr", "-an",
           "-c:v", "libx264", "-preset", "medium", "-threads", "1", "-pix_fmt", "yuv420p",
           "-g", "40", "-bf", "0", "-crf", "26", "-video_track_timescale", "20000",
           "-movflags", "+faststart", str(path)]
    subprocess.run(cmd, cwd=tmp, check=True)
    pts = subprocess.check_output(["ffprobe", "-loglevel", "error", "-select_streams", "v:0",
                                   "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(path)], text=True)
    assert [round(float(t) * FPS, 6) for t in pts.splitlines()] == ticks, path


def replay(job, dest):
    from t3p_score import Meter
    import t3_scene as ts
    from rollout_common import state_vector

    k, d = job["id"], job["d"]
    root = folder(d["split"])
    record = root / "records" / (k + ".json")
    trace = root / "traces" / (k + ".npz")
    row = read(record)
    assert row["checkpoint"] == job["checksum"] and row["id"] == k and row["model"] == MODEL
    assert all(d[key] == row[key] for key in ("family_id", "stage", "split", "purpose", "skill", "label", "scene_id"))
    assert row["track"] == job["track"] and row["limit"] == job["limit"]
    dest = Path(dest)
    movie = dest / "clips" / (k + ".mp4")
    receipt = dest / "verified" / (k + ".json")
    refs = dict(record=sha(record), trace=sha(trace), scorer=sha(SCORER), renderer=sha(Path(__file__)))
    if receipt.is_file() and movie.is_file():
        prev = read(receipt)
        if prev["source"] == refs and prev["video"] == sha(movie):
            return k, movie.stat().st_size
    n = row["ticks"]
    ticks = sorted(set(range(0, n, 5)) | set(row["events"].values()) | {n})
    assert ticks[0] == 0 and ticks[-1] == n and (n + 4) // 5 == row["queries"]
    with np.load(trace) as z:
        actions = z["actions"]
        states = z["state"]
        poses = z["pose"]
        touch = z["touch"]
        assert np.array_equal(actions, z["chunks"][:, :5].reshape(-1, 7)[:n])
        assert len(actions) == n
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(prefix="v10-replay-", dir="/tmp") as work:
        tmp = Path(work)
        r = ts.make_rig(job["scene"], d["actor_slot"], d["target_slot"], folder=tmp, render=True)
        try:
            r.reset()
            r.clearance.tick = lambda: None
            m = Meter(r, d, job["alt"])
            actual = [state_vector(r.obs)]
            wanted = set(ticks)
            for t in range(n + 1):
                assert r.t == t
                if t in wanted:
                    rgb = capture(r.env, digest if t < n and t % 5 == 0 else None)
                    path = tmp / f"{t}.ppm"
                    path.write_bytes(f"P6\n{SIZE*2} {SIZE}\n255\n".encode() + rgb.tobytes())
                if t < n:
                    r.step(actions[t])
                    actual.append(state_vector(r.obs))
                    m.tick()
            report = json.loads(json.dumps(m.report(), default=lambda x: x.item(), allow_nan=False))
            for key, v in report.items():
                assert v == row[key], (k, key, v, row[key])
            for title, observed, archived in [
                ("state", actual, states), ("pose", m.trace, poses), ("touch", m.marks, touch)
            ]:
                same = np.asarray(observed, dtype=archived.dtype)
                assert np.array_equal(same, archived), (k, title, np.abs(same-archived).max())
            assert digest.hexdigest() == row["frames_sha256"], (k, "camera hash", digest.hexdigest())
            settings = json.loads(json.dumps(m.s, default=lambda x: x.tolist()))
            places = {}
            if d["skill"] == "transfer" and row["details"]:
                places = {a: m.k.m[a] for a in ("target_top_mm", "goal_height_mm","final_xyz_target_mm",
                                                  "touching_target") if a in m.k.m}
                places.update(target_contact_ticks=m.k.m["target_contact_ticks"])
            extra = dict(max_height=round(float((poses[:, 16].max() - r.p0[2]) * 1000), 1),
                         robot_interference=int(touch[:, 2].sum()), actor_interference=int(touch[:, 3].sum()),
                         gripped_ticks=int(touch[:, 5].sum()), place=places)
        finally:
            r.close()
        part = movie.with_suffix(".partial.mp4")
        encode(tmp, ticks, part)
        part.replace(movie)
    data = dict(id=k, source=refs, video=sha(movie), policy_pixels=digest.hexdigest(), ticks=ticks,
                resolved=settings, extra=extra, bytes=movie.stat().st_size)
    write_json(receipt, json.loads(json.dumps(data, default=lambda x: x.tolist(), allow_nan=False)))
    return k, data["bytes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out_dir", type=Path, default=HOME)
    args = ap.parse_args()
    dest = args.out_dir.resolve()
    if args.limit is not None:
        assert dest != HOME and args.limit >= 16
    for a in ("clips", "verified"):
        (dest / a).mkdir(exist_ok=True, parents=True)
    with exclusive(dest / "render.lock"):
        todo = sorted(jobs(), key=lambda j: j["id"])
        if args.limit:
            selected = [next(j for j in todo if j["d"]["skill"] == skill and j["track"] == tr)
                        for skill in ("strike", "cut", "insert", "pour", "transfer", "wipe", "poke") for tr in "AB"]
            todo = list({j["id"]: j for j in selected + todo}.values())[:args.limit]
        assert len({j["id"] for j in todo}) == len(todo)
        start = time.monotonic()
        size, errors = 0, {}
        with ProcessPoolExecutor(max_workers=args.workers, initializer=setup,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(replay, j, dest): j["id"] for j in todo}
            for i, f in enumerate(as_completed(futures), start=1):
                try:
                    k, amount = f.result()
                    size += amount
                except Exception:
                    errors[futures[f]] = traceback.format_exc()
                    if len(errors) <= 4:
                        print(errors[futures[f]], flush=True)
                if i % 32 == 0 or i == len(todo) or i == 1:
                    print(i, "/", len(todo), "errors", len(errors), "MiB", round(size / 2**20, 2),
                          "seconds", round(time.monotonic()-start, 1), flush=True)
        write_json(dest / "render_status.json", dict(count=len(todo), errors=errors, bytes=size, size=SIZE))
        if errors:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
