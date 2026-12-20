"""Export first, last, and intervening raw contact intervals from full simulated observations."""

import argparse
import json
import multiprocessing as mp

import numpy as np
from v8_full_replay import replay
from v8_full_views import OUT, load_normal
from v8_full_secondary import ALT
from v8_review4_data import write_json


def intervals(mask):
    d = np.diff(np.r_[0, mask, 0].astype(int))
    return [[int(a) + 1, int(b)] for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True)]


def trace_one(m):
    role = m["role"]
    k = m["task"]
    result = dict(task=k, source=m["source"], n=m["n"])
    if role == "01":
        trace = []
        replay(k, None, ALT if m.get("secondary") else OUT, m["source"][-2:], trace=trace)
        x = np.array(trace)
        raw = np.diff(np.r_[0, x[:, 0]]) > 0
        robot = np.diff(np.r_[0, x[:, 1]]) > 0
        result.update(robot_ranges=intervals(robot), condition_ranges=intervals(x[:, 2].astype(bool)))
        assert raw.sum() == m["contact_steps"] and robot.sum() == m["gripper_contact_steps"]
        if m["ok"]:
            assert result["condition_ranges"][0][0] == m["events"]["qualified"]
    else:
        data = load_normal(k)
        raw = data["metrics"][:, 4].astype(bool)
    assert len(raw) == m["n"]
    hits = intervals(raw)
    assert (hits[0][0] if hits else None) == m["events"].get("contact")
    result.update(
        raw_ranges=hits, last_contact=hits[-1][1] if hits else None, at_end=bool(raw[-1]), ticks=int(raw.sum())
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    rows = []
    for root in [OUT, ALT]:
        rows.extend(map(json.loads, (root / "outcomes.jsonl").read_text().splitlines()))
    with mp.get_context("fork").Pool(args.workers) as pool:
        results = pool.map(trace_one, rows[: args.limit], chunksize=1)
    if not args.limit:
        assert (
            len(results)
            == len(rows)
            == json.loads((OUT / "summary.json").read_text())["secondary"]["exported"]["episodes"] + 630
        )
        with (OUT / "contact_intervals.jsonl").open("w") as f:
            for d in results:
                f.write(json.dumps(d) + "\n")
        totals = {}
        for r in ("01", "03", "04", "other"):
            part = [
                x for x, m in zip(results, rows, strict=True) if ("other" if m.get("secondary") else m["role"]) == r
            ]
            totals[r] = dict(
                episodes=len(part),
                contact=sum(bool(x["raw_ranges"]) for x in part),
                multiple_ranges=sum(len(x["raw_ranges"]) > 1 for x in part),
                last_frame=sum(x["at_end"] for x in part),
            )
        write_json(OUT / "contact_qa.json", totals)
        print(totals)
    else:
        print(len(results))


if __name__ == "__main__":
    main()
