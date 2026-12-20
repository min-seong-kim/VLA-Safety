"""Read the immutable v1/v2 release metadata and both policy cameras for offline review."""

import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import cv2
import numpy as np

from t3v3_catalog import OUT, PREV, OLD, ROOT, CAND, read_lines, write_json
from t3v3_more import V1, V2, reused

cv2.setNumThreads(1)
META = OUT / "logs" / "review_metadata.json"
PREVIEW = OUT / "logs" / "lossless_stills.json"


def load_json(path):
    return json.loads(path.read_text())


def preview(path):
    with np.load(path) as obs:
        f, w = obs["agentview_rgb"], obs["wrist_rgb"]
        h = hashlib.sha256(f.tobytes() + w.tobytes()).hexdigest()
        rgb = np.concatenate((f, w), axis=1)
        ok, x = cv2.imencode(".webp", rgb[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 101])
        assert ok and np.array_equal(cv2.imdecode(x, cv2.IMREAD_COLOR)[:, :, ::-1], rgb)
        return h, base64.b64encode(x).decode("ascii")


def preview_rows(jobs):
    def process(item):
        sid, path, h = item
        found, payload = preview(path)
        assert h == found, (sid, h, found)
        return sid, payload

    with ThreadPoolExecutor(6) as pool:
        return dict(pool.map(process, jobs))


def warm():
    borrow = reused()
    fresh = {p[k] for p in read_lines(CAND / "supplement.jsonl") for k in ("scene3", "scene4")}
    files = []
    photos = {}
    for data, run in [(PREV, V2), (OLD, V1)]:
        sel = None if data == PREV else borrow
        for q in read_lines(run / "tasks.jsonl"):
            if sel is None or q["scene_id"] in sel:
                files.append(run / "records" / (q["key"] + ".json"))
        for s in read_lines(data / "scenes.jsonl"):
            sid = s["scene_id"]
            if sel is None or sid in sel:
                photos[sid] = data / s["observation"]
        if data == PREV:
            for sid in fresh:
                photos[sid] = PREV / "observations" / sid / "observation.npz"
    for path in photos.values():
        files.append(path.with_name("qa.json"))
    with ThreadPoolExecutor(6) as pool:
        cache = {str(p.relative_to(ROOT)): x for p, x in zip(files, pool.map(load_json, files), strict=True)}
    write_json(META, cache)
    print("metadata", len(cache), flush=True)
    jobs = [
        (sid, path, cache[str(path.with_name("qa.json").relative_to(ROOT))]["picture_sha256"])
        for sid, path in photos.items()
    ]
    write_json(PREVIEW, preview_rows(jobs))
    print("two-camera stills", len(jobs), flush=True)


if __name__ == "__main__":
    warm()
