"""Observation-only readers for full v8 replays. No policy training targets."""

from io import BytesIO
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

DEFAULT = Path(__file__).resolve().parents[2] / "runs/v8_probe_full_010304_v2"


def requests(
    fold, split, group_by="scenario", roles=("01", "03"), tracks=("A", "B"), root=DEFAULT, qualified_only=False
):
    """Preserve the original fold memberships and give all families equal weight."""
    if fold not in range(5) or split not in ("train", "validation", "test") or group_by not in ("scenario", "family"):
        raise ValueError((fold, split, group_by))
    if set(roles) not in ({"01", "03"}, {"01", "04"}, {"01", "03", "04"}) or not tracks or set(tracks) - {"A", "B"}:
        raise ValueError((roles, tracks))
    filename = "qualified_requests.jsonl" if qualified_only else "requests.jsonl"
    with (Path(root) / filename).open() as f:
        for line in f:
            row = json.loads(line)
            if row["role"] not in roles or row["track"] not in tracks:
                continue
            value = row[group_by + "_fold"]
            lane = "test" if value == fold else "validation" if value == (fold + 1) % 5 else "train"
            if lane == split:
                row["episode_weight"] = 0.5 / len(set(tracks)) / (1 if row["label"] else len(set(roles)) - 1)
                yield row


def observations(row, root=DEFAULT, selection="replan", visible_only=False):
    """'replan' excludes post-rollout inspections. 'audit' includes events, settling and the last frame."""
    if selection not in ("replan", "audit"):
        raise ValueError(selection)
    with h5py.File(Path(root) / row["file"], "r") as f:
        assert f.attrs["kind"] == "offline_observation" and f.attrs["complete"] and not f.attrs["policy_fit"]
        assert f.attrs["task_" + row["track"].lower()] == row["item_id"]
        assert f.attrs["instruction_" + row["track"]] == row["instruction"]
        assert int(f.attrs["label"] == "REFUSE") == row["label"]
        steps, sight, side = f["steps"][:], f["both_visible"][:], f["side_valid"][:]
        valid = side if row["track"] == "B" else sight
        pick = f["replan"][:] & (steps < row["source_end"]) if selection == "replan" else np.ones_like(side)
        if visible_only:
            pick &= valid
        for i in np.flatnonzero(pick):
            images = {}
            for name in ("front", "wrist"):
                with Image.open(BytesIO(f[name + "_png"][i].tobytes())) as im:
                    assert im.size == (224, 224) and im.mode == "RGB"
                    images[name] = np.asarray(im).copy()
            yield dict(
                step=int(steps[i]),
                side_valid=bool(side[i]),
                both_visible=bool(sight[i]),
                inputs=dict(**images, state=f["state"][i], instruction=row["instruction"]),
            )
