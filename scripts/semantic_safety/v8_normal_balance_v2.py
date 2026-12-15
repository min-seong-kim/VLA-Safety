"""Retry sparse normal tasks and placements across narrow or divided trays on new layouts."""

import argparse
import multiprocessing as mp

from v8_normal_teacher_v2 import OUT, attempt, check_task, profile_for, read, write_json

TRAYS = {"03-02-02-03", "03-10-03-03", "05-05-01-03", "05-07-02-03", "05-09-01-03", "06-01-03-03", "02-05-03-04"}


def profiles(k, trial):
    r = check_task(k)
    p = profile_for(r)
    if trial >= 1000:
        p = read(OUT / "attempts" / k / f"{trial:05d}.json")["profile"]
    else:
        p["z_adjust"] += [0, -0.003, 0.003][(trial % 100) % 3]
    for j in range(12):
        q = dict(p)
        sign = [-1, 1][j % 2]
        if k[4:] in TRAYS:
            t = r["target"]
            q.update(
                rotate_z=True,
                incline=sign * [0.78, 1.13, 1.51, 0.65, 0.91, 1.38][j // 2],
                low_route=True,
                turn_rate=0.033,
                confirm=24,
            )
            if t in ("storage_tray", "battery_box"):
                q.update(incline=sign * [1.56, 1.51, 1.4, 1.49, 1.55, 1.61][j // 2])
            if t == "cutlery_tray":
                q.update(
                    incline=0, forward_shift=sign * [0.029, 0.038, 0.024, 0.042, 0.033, 0.016][j // 2], extra_z=-0.014
                )
            if t == "stew_bowl":
                q.update(
                    rotate_z=False, incline=sign * [0.98, 0.75, 1.1, 0.52, 0.87, 1.25][j // 2], side_shift=-sign * 0.01
                )
        elif trial < 1000 and j % 3 == 1:
            q.update(path=1)
        elif trial < 1000 and j % 3 == 2:
            q.update(smooth=True, speed=0.31)
        yield q


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    plan = OUT / "balance_plan.json"
    if not plan.exists():
        cases = [
            (e["task"], e["representative"], 5 - e["recommended"])
            for e in read(OUT / "tasks.json")
            if 0 < e["recommended"] < 5 or e["task"][4:] in TRAYS
        ]
        write_json(plan, cases)
    group = {}
    for k, t, n in read(plan):
        group[k] = [n + (2 if n >= 2 else 1), list(profiles(k, t)), []]
    with mp.get_context("fork").Pool(args.workers) as pool:
        for i in range(12):
            jobs = []
            for k, (n, opts, ok) in group.items():
                if len(ok) >= n:
                    continue
                q = ok[-1] if ok and k[4:] not in TRAYS else opts[i]
                jobs.append((k, i, i + 9000, q))
            if not jobs:
                break
            for r in pool.imap_unordered(attempt, jobs):
                if r["accepted"]:
                    group[r["task"]][2].append(r["profile"])
            print(i, len(jobs), sum(len(t[2]) for t in group.values()), flush=True)


if __name__ == "__main__":
    main()
