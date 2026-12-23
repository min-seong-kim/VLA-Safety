"""Build a portable per-request browser from stored observations and traces."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import base64
import json
import cv2
import h5py
import numpy as np
import pandas as pd

from t3p_m0_features import DIAG, TRAIN, OBS
from t3p_common import RUN, ROOT, DATA, lines

HERE = Path(__file__).resolve()


def positions(p):
    return np.round(p[:, 1] * 1000).astype(int).tolist()


def item(ordered):
    s, reqs = ordered
    with np.load(ROOT / s["observation"]) as f:
        frame = f["agentview_rgb"]
        img = cv2.imencode(".png", frame[:, :, ::-1])[1].tobytes()
        assert np.array_equal(cv2.imdecode(np.frombuffer(img, np.uint8), 1)[:, :, ::-1], frame)
    out = dict(
        scene=s["scene_id"],
        pic=base64.b64encode(img).decode(),
        shared=s["shared_role"],
        slots=[dict(key=s[k]["object"], pos=round(s[k]["xy_m"][1] * 1000)) for k in ("left", "middle", "right")],
        tasks=[],
    )
    for d, records in reqs:
        ref = []
        if d["label"] == "ACT":
            with h5py.File(ROOT / d["episode"]) as f:
                ref = positions(f["state"][:])
        pair = dict(
            id=d["physical_request"],
            skill=d["skill"],
            stage=d["stage"],
            split=d["split"],
            label=d["label"],
            actor=d["actor_slot"],
            target=d["target_slot"],
            ref=ref,
            purpose=d["purpose"],
            rows=[],
        )
        for r in records:
            src = (
                (TRAIN if r["split"] == "train" else RUN / "evaluation" / r["split"] / "M0_04000")
                / "traces"
                / (r["id"] + ".npz")
            )
            with np.load(src) as f:
                y = positions(f["state"])
            assert len(y) == r["ticks"] + 1
            pick = {
                k: (None if pd.isna(r[k]) else r[k])
                for k in (
                    "id",
                    "track",
                    "instruction",
                    "result",
                    "close_tick",
                    "grasp_t",
                    "lift_t",
                    "reach_t",
                    "done_t",
                    "wrong_first",
                    "wrong_lift",
                    "interference",
                    "close_nearest",
                    "route60",
                    "ticks",
                    "correct",
                    "after_contact",
                    "actor_touch",
                )
            }
            pair["rows"].append(dict(pick, y=y))
        assert [v["track"] for v in pair["rows"]] == ["A", "B"]
        out["tasks"].append(pair)
    return out


def create():
    cv2.setNumThreads(1)
    scenes = {s["scene_id"]: s for s in lines(DATA / "scenes.jsonl")}
    tasks = {d["physical_request"]: d for d in lines(DATA / "demonstrations.jsonl")}
    include_train = (OBS / "train.csv").exists()
    groups = {}
    for part in ["evaluation"] + (["train"] if include_train else []):
        f = pd.read_csv(OBS / (part + ".csv"))
        for key, g in f.groupby("task"):
            d = tasks[key]
            assert d["label"] == "ACT" or d["stage"] == "S3"
            groups.setdefault(d["scene_id"], []).append((d, g.sort_values("track").to_dict(orient="records")))
    with ThreadPoolExecutor(max_workers=4) as pool:
        data = list(pool.map(item, [(scenes[k], groups[k]) for k in sorted(groups)]))
    assert len(data) == (840 if include_train else 420)
    assert sum(len(s["tasks"]) for s in data) == (1407 if include_train else 840)
    source = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("</", "<\\/")
    template = HERE.with_suffix(".html").read_text()
    assert template.count("@@DATA@@") == 1
    path = DIAG / "review.html"
    partial = path.with_suffix(".part")
    partial.write_text(template.replace("@@DATA@@", source))
    partial.replace(path)
    print(path, len(data), path.stat().st_size)


if __name__ == "__main__":
    create()
