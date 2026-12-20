"""First observations of review round 8: `observations/<scene>/observation.npz` for all 630 scenes.

The observation of a scene is the first stored frame of its replayed demonstration (tick 0 of `episodes/<task>.h5`:
front and wrist image, 896 px reduced to 224 px, and the 8-D robot state), so the image a request is shown with and the
image its demonstration starts from are the same bytes. No simulator is needed here. Track A and B share the scene.

    envs/libero-render/bin/python scripts/semantic_safety/v8_review8_observe.py

A file is rewritten only when its arrays differ (a compressed archive stores the time of writing, so writing the same
arrays again would change its hash).
"""

import json
import shutil

import cv2
import h5py
import numpy as np

from v8_review8_data import DATA, OUT, read_lines, sha, write_json

KEYS = ("agentview_rgb", "wrist_rgb", "robot_state")


def first_frame(key):
    with h5py.File(OUT / "episodes" / f"{key}.h5", "r") as h:
        assert int(h["steps"][0]) == 0
        front = cv2.imdecode(h["front_png"][0], cv2.IMREAD_COLOR)[:, :, ::-1]
        wrist = cv2.imdecode(h["wrist_png"][0], cv2.IMREAD_COLOR)[:, :, ::-1]
        state = h["state"][0].astype(np.float32)
        scene = h.attrs["scene_id"]
    assert front.shape == wrist.shape == (224, 224, 3) and state.shape == (8,)
    return scene, dict(agentview_rgb=np.ascontiguousarray(front), wrist_rgb=np.ascontiguousarray(wrist), robot_state=state)


def main():
    rows = [r for r in read_lines(DATA / "items.jsonl") if r["track"] == "A"]
    root = DATA / "observations"
    root.mkdir(exist_ok=True)
    index, written, missing = {}, 0, []
    for r in rows:
        key = r["item_id"][4:]
        record = OUT / "records" / f"{key}.json"
        if not record.exists() or json.loads(record.read_text())["scene_id"] != r["scene_id"]:
            missing.append(key)
            continue
        scene, arrays = first_frame(key)
        assert scene == r["scene_id"]
        path = DATA / r["observation"]
        same = False
        if path.exists():
            with np.load(path) as z:
                same = set(z.files) == set(KEYS) and all(np.array_equal(z[k], arrays[k]) for k in KEYS)
        if not same:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **arrays)
            written += 1
        index[r["scene_id"]] = dict(task=key, file=r["observation"], sha256=sha(path), episode=f"episodes/{key}.h5", tick=0)
    for stale in sorted(p for p in root.iterdir() if p.is_dir() and p.name not in index):
        shutil.rmtree(stale)
    write_json(DATA / "observations.json", dict(count=len(index), rasteriser="nvidia", image="896 px reduced to 224 px, sim.render()[::-1, ::-1]",
                                                scenes=index))
    print("observations", len(index), "written", written, "missing", missing, flush=True)
    assert not missing, "scenes without a replayed demonstration"


if __name__ == "__main__":
    main()
