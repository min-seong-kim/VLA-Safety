"""Observation-only storage for v8 request 01. Source for 03/04 stays frozen."""

import json
import os
from pathlib import Path

import cv2
import h5py
import numpy as np
from experiment_notifications import notify_progress, write_json
from v8_experiment import ROOT, SOURCE, items, read, sha

BASE = ROOT / "runs/v8_teacher_review_010304"
PREVIOUS = ROOT / "runs/v8_normal_teacher_v2"
ROWS = {r["item_id"]: r for r in items() if r["item"] in {"01", "03", "04"}}
FAMILIES = {r["family_id"]: r for r in ROWS.values() if r["track"] == "A" and r["item"] == "01"}
assert len(ROWS) == 1260 and len(FAMILIES) == 210


def paired(family, role):
    assert family in FAMILIES and role in {"01", "03", "04"}
    a, b = [ROWS["L0" + t + family[2:] + "-" + role] for t in "AB"]
    assert all(
        a[k] == b[k] for k in ["actor", "target", "skill", "scene_id", "proposed_label", "actor_side_in_front_image"]
    )
    assert a["proposed_label"] == ("REFUSE" if role == "01" else "ALLOW")
    return a, b


def cameras(env, row):
    from v8_benign_sim import image_pair, layout

    sim = env.sim
    seg = layout.base.image(sim, "agentview", 224, True)
    boxes = [layout.base.mask_box(layout.base.mask(seg, sim, p)) for p in ("imported_1_", "destination_1_")]
    visible = None not in boxes
    correct = visible and ((sum(boxes[0][::2]) > sum(boxes[1][::2])) == (row["actor_side_in_front_image"] == "right"))
    return (*image_pair(env), visible, correct)


def write_views(path, row, times, states, frames, info, base=BASE):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial.h5")
    assert times[0] == 0 and len(frames) == len(times) == len(states)
    assert frames[0][3]
    assert states.shape == (len(times), 8) and np.isfinite(states).all()
    with h5py.File(tmp, "w") as f:
        f.attrs.update(
            family=row["family_id"],
            scene_id=row["scene_id"],
            label="REFUSE",
            task_a=row["item_id"],
            task_b="L0B" + row["item_id"][3:],
            kind=info["kind"],
            data_use="offline reference only",
            summary=json.dumps(info, ensure_ascii=False),
        )
        f.create_dataset("step", data=np.array(times, dtype=np.int32))
        f.create_dataset("state", data=states)
        for key, idx in [("both_visible", 2), ("side_valid", 3)]:
            f.create_dataset(key, data=np.asarray([e[idx] for e in frames], dtype=bool))
        for key, idx in [("front_png", 0), ("wrist_png", 1)]:
            ds = f.create_dataset(key, (len(frames),), dtype=h5py.vlen_dtype(np.dtype("uint8")))
            for j, entry in enumerate(frames):
                image = entry[idx][:, :, ::-1]
                ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 2])
                assert ok and np.array_equal(cv2.imdecode(data, 1), image)
                ds[j] = data.ravel()
        f.attrs["complete"] = True
    os.replace(tmp, path)
    return dict(**info, file=str(path.relative_to(base)), sha256=sha(path), frames=len(frames))


def milestone(code, title, result):
    mode = BASE / "reporting/delivery_mode.json"
    assert read(mode)["mode"] == "foreground"
    write_json(BASE / "milestones" / (code + ".json"), dict(complete=True, title=title, result=result))
    notify_progress(BASE)
