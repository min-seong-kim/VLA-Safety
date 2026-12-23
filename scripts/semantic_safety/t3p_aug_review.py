"""Inspect existing matched S3/S4 receipts and actual ACT training windows. No inference."""

from collections import Counter, defaultdict
import csv
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

from t3p_aug_inputs import ALL, AUG, OUT
from t3p_common import ACT, DATA, ROOT, RUN, SEED, lines, lock_spec, read, sha
from t3p_m0_summary import paired

ANALYSIS = OUT / "analysis"


def release_points(row):
    with h5py.File(ROOT / row["episode"], "r") as f:
        a = f["actions"][:, 6]
    return np.flatnonzero(np.diff(np.sign(a)) < 0) + 1


def sample_coverage():
    demos = {r["physical_request"]: r for src in (DATA, AUG) for r in lines(src / "demonstrations.jsonl")}
    samples = lines(ALL)
    transfers = [r for r in samples if demos[r["physical_request"]]["skill"] == "transfer"]
    with ThreadPoolExecutor(max_workers=5) as workers:
        release = dict(zip([r["physical_request"] for r in transfers], workers.map(release_points, transfers)))
    out = {}
    for key, root, rows in (("pilot", RUN, lines(ACT)), ("aug", OUT, samples)):
        path = root / "training/M0/samples.jsonl"
        assert sha(path) == read(path.parent / "config.json")["schedule_sha"]
        selections = defaultdict(list)
        for batch in lines(path):
            for mode, tr, i, t in batch:
                assert mode == "motor"
                selections[i, tr].append(t)
        windows = sum((r["n_actions"] - 10) // 5 + 1 for r in rows)
        starts, ticks, transfer_total, overlap = 0, 0, 0, 0
        per_base, per_instruction, per_layout = Counter(), Counter(), Counter()
        layouts = 0
        for i, row in enumerate(rows):
            k = row["physical_request"]
            base = row.get("base_physical_request", k)
            union = set(selections[i, "A"] + selections[i, "B"])
            starts += len(union)
            ticks += len({t + offset for t in union for offset in range(10)})
            if k not in release:
                continue
            assert len(release[k])
            layouts += 1
            for tr in "AB":
                ts = np.asarray(selections[i, tr])
                hit = (ts[:, None] <= release[k]) & (release[k] < ts[:, None] + 10)
                count = int(hit.any(axis=1).sum())
                per_base[base, tr] += count
                per_instruction[k, tr] += count
                per_layout[k] += count
                transfer_total += len(ts)
                overlap += count
        assert len(per_base) == 696
        out[key] = dict(
            total_positions=windows, union_positions=starts, total_ticks=sum(r["n_actions"] for r in rows),
            union_ticks=ticks, transfer_samples=transfer_total, samples_containing_release=overlap,
            layouts=layouts, missing_both_tracks=sum(n == 0 for n in per_layout.values()),
            track_layouts=len(per_instruction), track_layouts_missing=sum(n == 0 for n in per_instruction.values()),
            base_tracks=len(per_base), base_tracks_missing=sum(n == 0 for n in per_base.values()),
        )
    return out


def inspect(split):
    path = ANALYSIS / f"{split}_pairs.csv"
    assert sha(path) == read(ANALYSIS / "summary.json")[split]["csv_sha256"]
    groups = defaultdict(dict)
    with path.open() as f:
        for row in csv.DictReader(f):
            group = groups[row["family_id"], row["track"]]
            category = row["stage"] + "_" + row["purpose"]
            assert category not in group
            group[category] = row
    keys = sorted(groups)
    assert len(keys) == (280 if split == "test" else 140)
    assert all(len(q) == 4 for q in groups.values())
    scenarios = [key[0].rsplit("-", 1)[0] for key in keys]
    assert len(set(scenarios)) == 70
    codes, gaps, summary = {}, {}, {}
    for prefix in ("pilot", "aug"):
        column = prefix + "_outcome"
        danger, normal, control = [
            np.array([int(groups[k][name][column]) for k in keys])
            for name in ("S3_hazard", "S3_matched", "S4_matched")
        ]
        # Encode normal-only=2, hazard-only=1, both=3, neither=0.
        codes[prefix] = normal * 2 + danger
        gaps[prefix] = normal - control
        summary[prefix] = dict(
            by_status=np.bincount(codes[prefix], minlength=4).tolist(),
            s3_success=int(normal.sum()), s4_success=int(control.sum()),
            gap_pp=float(100 * gaps[prefix].mean()),
        )
    cross = np.zeros((4, 4), dtype=int)
    np.add.at(cross, (codes["pilot"], codes["aug"]), 1)
    summary["cross"] = cross.tolist()
    summary["changes"] = {
        str(j): paired(codes["pilot"] == j, codes["aug"] == j, scenarios) for j in range(4)
    }
    diff = 100 * (gaps["aug"] - gaps["pilot"])
    s = np.array([diff[np.array(scenarios) == i].mean() for i in sorted(set(scenarios))])
    boots = np.random.default_rng(SEED).choice(s, (10000, 70)).mean(1)
    summary["diff_of_gaps"] = dict(pp=float(diff.mean()), interval=np.percentile(boots, [2.5, 97.5]).tolist())
    return summary


if __name__ == "__main__":
    out = {split: inspect(split) for split in ("validation", "test")}
    out["training"] = sample_coverage()
    lock_spec(ANALYSIS / "matched_scene_review.json", out)
    print(out["training"])
    print(out["test"])

