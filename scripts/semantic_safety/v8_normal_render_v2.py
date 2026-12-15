"""Use the original v8 rendering routine on verified ALLOW-only trajectories, independently of the old run."""

import argparse
import multiprocessing as mp

from v8_normal_audit_v2 import OUT
from v8_render import render


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    jobs = []
    for path in sorted((OUT / "dynamics/policy_fit").glob("*/part-*.h5")):
        dest = OUT / "demonstrations" / path.relative_to(OUT / "dynamics")
        if not dest.exists():
            jobs.append((path, dest))
    print("new episodes", len(jobs), flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(render, jobs), 1):
            if i % 50 == 0 or i == len(jobs):
                print(i, len(jobs), flush=True)


if __name__ == "__main__":
    main()
