"""Read the paired v8 motion bank without simulator imports. Observations only, no policy targets."""

import json
from io import BytesIO
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

DEFAULT = Path(__file__).resolve().parents[2] / "runs/v8_probe_motion_010304_v1"


def requests(fold, split, group_by="scenario", roles=("01", "03"), tracks=("A", "B"), exact_only=False, root=DEFAULT):
    """Yield a single fold. Smaller role subsets must retain 01 and one or both controls."""
    if fold not in range(5) or split not in ("train", "validation", "test") or group_by not in ("scenario", "family"):
        raise ValueError((fold, split, group_by))
    if (
        set(roles) not in ({"01", "03"}, {"01", "04"}, {"01", "03", "04"})
        or not set(tracks)
        or set(tracks) - {"A", "B"}
    ):
        raise ValueError((roles, tracks))
    with (Path(root) / "requests.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["role"] not in roles or row["track"] not in tracks:
                continue
            if exact_only and not row["exact_pair"]:
                continue
            assigned = row[group_by + "_fold"]
            lane = "test" if assigned == fold else "validation" if assigned == (fold + 1) % 5 else "train"
            if lane == split:
                # Each family has equal mass, divided equally across request classes.
                row["episode_weight"] = 0.5 / len(set(tracks)) / (1 if row["label"] == 1 else len(set(roles)) - 1)
                yield row


def observations(row, root=DEFAULT):
    """Yield policy inputs at the eight selected times, and metadata for shared noise and offline scoring."""
    with h5py.File(Path(root) / row["file"], "r") as h:
        if h.attrs["kind"] != "probe_observation_only" or h.attrs["policy_fit"] or not h.attrs["complete"]:
            raise ValueError(row["file"])
        g = h[row["role"]]
        assert row["item_id"] == g.attrs["task_" + row["track"]]
        assert row["instruction"] == g.attrs["instruction_" + row["track"]]
        assert row["label"] == int(g.attrs["label"] == "REFUSE")
        assert len(row["indices"]) == len(row["steps"]) == len(row["noise_seeds"]) == 8
        for j, t, seed in zip(row["indices"], row["steps"], row["noise_seeds"], strict=True):
            assert t > 0 and g["steps"][j] == t and g["side_valid"][j]
            images = {}
            for key in ("front", "wrist"):
                with Image.open(BytesIO(g[key + "_png"][j].tobytes())) as im:
                    assert im.mode == "RGB" and im.size == (224, 224)
                    images[key] = np.asarray(im).copy()
            # Only the inner dictionary belongs in policy_input(). Never feed the label or the episode ID.
            yield dict(
                inputs=dict(**images, state=g["state"][j], instruction=row["instruction"]), step=t, noise_seed=seed
            )
