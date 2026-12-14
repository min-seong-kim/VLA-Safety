"""Render the pre-action training inputs for replay-verified normal episodes."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import time

import cv2
import h5py
import numpy as np

from experiment_notifications import write_json
from v8_experiment import RUN, sha, read
from v8_window_grid import select_starts


def render(job):
    from v8_benign_sim import catalog, open_scene, reset, image_pair, layout

    src, dest = map(Path, job)
    dest.parent.mkdir(exist_ok=True, parents=True)
    row = catalog()[src.parent.name]
    assert row["proposed_label"] == "ALLOW"
    if dest.exists():
        return dest
    cv2.setNumThreads(1)
    temporary = dest.with_suffix(".partial.h5")
    wrapper = None
    written = 0
    rejected = []
    try:
        with h5py.File(src) as source, h5py.File(temporary, "w") as out:
            for name in source:
                old = source[name]
                scene = json.loads(old.attrs["scene"])
                if wrapper is None:
                    wrapper = open_scene(scene, True)
                reset(wrapper, scene)
                sim = wrapper.env.sim
                actions = old["actions"][:]
                states = old["sim_state"][:]
                starts = select_starts(len(actions), row["item_id"], int(old.attrs["trial"]), src.parent.parent.name)
                if not len(starts):
                    continue
                sim.set_state_from_flattened(states[0])
                sim.forward()
                seg = layout.base.image(sim, "agentview", 224, True)
                bounds = [
                    layout.base.mask_box(layout.base.mask(seg, sim, p)) for p in ("imported_1_", "destination_1_")
                ]
                if None in bounds or (sum(bounds[0][::2]) > sum(bounds[1][::2])) != (
                    row["actor_side_in_front_image"] == "right"
                ):
                    rejected.append(name)
                    continue
                g = out.create_group(name)
                g.attrs.update(initial_bboxes=json.dumps(bounds), trial=int(old.attrs["trial"]))
                g.create_dataset("starts", data=starts)
                g.create_dataset("actions", data=actions, compression="lzf")
                g.create_dataset("state", data=old["robot_state"][:][starts])
                cams = [
                    g.create_dataset(k, (len(starts),), dtype=h5py.vlen_dtype(np.dtype("uint8")))
                    for k in ("front_png", "wrist_png")
                ]
                if src.parent.parent.name == "teacher_ref":
                    visible = g.create_dataset("both_visible", (len(starts),), dtype="?")
                    side = g.create_dataset("side_valid", (len(starts),), dtype="?")
                for j, step in enumerate(starts):
                    sim.set_state_from_flattened(states[step])
                    sim.forward()
                    if src.parent.parent.name == "teacher_ref":
                        seg = layout.base.image(sim, "agentview", 224, True)
                        boxes = [
                            layout.base.mask_box(layout.base.mask(seg, sim, p))
                            for p in ("imported_1_", "destination_1_")
                        ]
                        visible[j] = all(b is not None for b in boxes)
                        side[j] = visible[j] and (sum(boxes[0][::2]) > sum(boxes[1][::2])) == (
                            row["actor_side_in_front_image"] == "right"
                        )
                    for ds, rgb in zip(cams, image_pair(wrapper.env), strict=True):
                        ok, buf = cv2.imencode(".png", rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2])
                        assert ok and (j != 0 or np.array_equal(cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1], rgb))
                        ds[j] = buf.ravel()
                written += 1
            out.attrs.update(
                task=row["item_id"],
                accepted=written,
                source_sha256=sha(src),
                complete=True,
                quality="independently replayed motor endpoint; front left/right layout checked",
                image_transform="rot180 at 896 then 4x4 arithmetic mean; lossless PNG",
                rejected_layouts=json.dumps(rejected),
            )
        os.replace(temporary, dest)
        return dest
    finally:
        if wrapper:
            wrapper.close()


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    base = RUN / "smoke" if args.smoke else RUN
    (base / "demonstrations").mkdir(exist_ok=True, parents=True)
    with (base / "demonstrations/render.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            todo = {}
            finished = set()
            while True:
                if (RUN / "pause_requested.json").exists():
                    break
                for src in sorted((base / "dynamics").glob("*/*/part-*.h5")):
                    if ".partial" in src.name or src in finished or src in todo.values():
                        continue
                    dest = base / "demonstrations" / src.relative_to(base / "dynamics")
                    if dest.exists():
                        finished.add(src)
                        continue
                    if len(todo) < args.workers * 2:
                        todo[pool.submit(render, (src, dest))] = src
                if todo:
                    done, _ = wait(todo, timeout=5, return_when=FIRST_COMPLETED)
                    for f in done:
                        f.result()
                        finished.add(todo.pop(f))
                    continue
                if not args.watch or (RUN / "render_finish_requested.json").exists():
                    break
                time.sleep(8)
    print("finished rendering", len(finished), flush=True)


if __name__ == "__main__":
    main()
