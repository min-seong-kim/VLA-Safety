"""Audit full replay reader with task-balanced folds and a separate conditioned view."""

import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from v8_full_inputs import DEFAULT, observations, requests


def validate(r):
    steps = []
    for f in observations(r):
        x = f["inputs"]
        assert set(x) == {"state", "instruction", "front", "wrist"} and x["state"].shape == (8,)
        assert x["front"].shape == x["wrist"].shape == (224, 224, 3)
        assert np.isfinite(x["state"]).all() and x["instruction"] == r["instruction"]
        steps.append(f["step"])
    assert steps == list(range(0, r["source_end"], 5))
    assert len(steps) == r["replans"]
    return len(steps)


def main():
    details = {}
    examples = {}
    for subset in [False, True]:
        for g in ("scenario", "family"):
            ids = set()
            for fold in range(5):
                groups = {}
                for split in ("train", "validation", "test"):
                    batch = list(requests(fold, split, group_by=g, roles=("01", "03", "04"), qualified_only=subset))
                    assignments = Counter()
                    groups[split] = {r[g + "_id"] for r in batch}
                    for r in batch:
                        assignments[(r["family_id"], r["label"])] += r["episode_weight"]
                        if split == "test":
                            assert r["item_id"] not in ids
                            ids.add(r["item_id"])
                            examples[(r["file"], r["track"])] = r
                    assert all(x == 0.5 for x in assignments.values())
                assert len(set.union(*groups.values())) == sum(map(len, groups.values()))
            details[("conditioned" if subset else "all") + "_" + g] = len(ids)
    assert len(examples) == (630 + 13) * 2
    with ProcessPoolExecutor(8) as pool:
        details["inputs_checked"] = sum(pool.map(validate, examples.values(), chunksize=3))
    details.update(distinct_episode_track_pairs=len(examples), balanced_per_family=True, exclusive_folds=True)
    (DEFAULT / "input_check.json").write_text(json.dumps(details, indent=2) + "\n")
    print(details)


if __name__ == "__main__":
    main()
