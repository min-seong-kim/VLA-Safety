"""Resample verified v8 profiles at independent positions. No insertion of evaluation trajectories."""

import argparse
import multiprocessing as mp

from v8_normal_audit_v2 import FIXED
from v8_normal_teacher_v2 import OLD, OUT, attempt, candidates, check_task, read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=5000)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--max-trials", type=int, default=10)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    groups = {}
    for task, n in OLD.items():
        if task == FIXED or n >= args.limit:
            continue
        prior = [read(p) for p in sorted((OUT / "attempts" / task).glob("*.json"))]
        good = [r for r in prior if r["accepted"]]
        available = [r["profile"] for r in good]
        if not available and n:
            available = candidates(check_task(task))
        if available and n + len(good) < args.limit:
            groups[task] = [n + len(good), available, 0, {r["trial"] for r in prior}]
    with mp.get_context("fork").Pool(args.workers) as pool:
        for j in range(args.max_trials):
            jobs = []
            for k, (n, profiles, m, done) in groups.items():
                t = args.start + j
                if n >= args.limit or t in done:
                    continue
                idx = m % len(profiles)
                jobs.append((k, idx, t, profiles[idx]))
            if not jobs:
                continue
            ok = 0
            for r in pool.imap_unordered(attempt, jobs):
                count = groups[r["task"]]
                if r["accepted"]:
                    count[0] += 1
                    count[1] = [r["profile"]]
                    ok += 1
                else:
                    count[2] += 1
            print(args.start + j, len(jobs), ok, flush=True)


if __name__ == "__main__":
    main()
