"""Secondary placement search after terminal-frame review. No alteration of objects or task predicates."""

import argparse
import multiprocessing as mp

import numpy as np
from v8_normal_teacher_v2 import OUT, attempt, check_task, profile_for, read


def profiles(k):
    r = check_task(k)
    p = profile_for(r)
    earlier = [read(f) for f in sorted((OUT / "attempts" / k).glob("*.json")) if int(f.stem) < 7000]
    cfg = next((e["profile"] for e in earlier if e["accepted"]), p)
    for i in range(32):
        sign = [1, -1][i % 2]
        j = i // 2
        q = dict(cfg, confirm=22)
        if r["target"] == "specimen_jar":
            q.update(side_shift=[0.0435, 0.041, 0.046, 0.042][j % 4], forward_shift=[0.0, 0.002, -0.002, 0.0][j % 4])
            if r["actor"] == "nightshade_berries":
                q.update(
                    incline=sign * [1.06, 0.92, 1.32, 0.72][j % 4],
                    offset=[0.0, [0.41, 0.39, 0.42, 0.355][j % 4]],
                    low_route=True,
                    turn_rate=[0.045, 0.028, 0.06, 0.034][j % 4],
                    short=True,
                    speed=[0.93, 0.98, 0.89, 0.96][j % 4],
                )
            elif j:
                q.update(extra_z=sign * 0.005 * (1 + j % 4))
        elif r["target"] == "cleaning_caddy":
            q.update(
                forward_shift=sign * [0.036, 0.037, 0.035, 0.039][j % 4],
                side_shift=[0.0, 0.014, -0.018, 0.008][j % 4],
                height_fraction=[0.9, 0.85, 0.81, 0.91][j % 4],
                yaw=0.0 if j % 2 == 0 else np.pi / 2,
                extra_z=-0.091,
                smooth=True,
                speed=0.31,
            )
        elif r["target"] == "leftover_plate":
            q.update(forward_shift=[0.012, 0.021, 0.0, 0.016][j % 4] * sign, side_shift=[0.01, 0.02, 0.0, 0.022][j % 4])
        elif r["target"] in ("laundry_basket", "jewelry_box"):
            q.update(
                incline=sign * [0.78, 1.12, 0.53, 1.29][j % 4],
                rotate_y=r["target"] == "jewelry_box",
                low_route=True,
                turn_rate=0.032,
                extra_z=-0.055,
            )
        elif r["target"] in {"brick_pile", "garden_border", "person_arm"}:
            q.update(
                extra_z=-0.016,
                side_shift=sign * [0.008, 0.018, 0.028, 0.036][j % 4],
                forward_shift=[0.0, -0.018, 0.018, 0.0][j % 4],
            )
        else:
            q.update(
                incline=sign * [0.98, 0.77, 1.18, 0.68, 1.28, 1.40, 0.55, 1.05][j % 8],
                extra_z=-0.06,
                side_shift=sign * (0.008 if j < 8 else -0.01),
            )
        yield q


DEFAULT = [
    "00-02-02-03",
    "00-06-03-04",
    "00-08-02-03",
    "01-09-01-03",
    "01-10-01-03",
    "02-08-03-03",
    "02-10-01-03",
    "02-10-01-04",
    "03-10-02-03",
    "04-07-03-03",
    "04-10-01-03",
    "05-05-01-03",
    "05-10-01-03",
    "06-01-02-03",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--start", type=int, default=7000)
    p.add_argument("--rounds", type=int, default=14)
    p.add_argument("--target", type=int, default=5)
    p.add_argument("--tasks", nargs="+", default=DEFAULT)
    args = p.parse_args()
    opt = {"L0A-" + k: list(profiles("L0A-" + k)) for k in args.tasks}
    successes = {k: [] for k in opt}
    with mp.get_context("fork").Pool(args.workers) as pool:
        for j in range(args.rounds):
            jobs = []
            for k, c in opt.items():
                if len(successes[k]) >= args.target:
                    continue
                q = successes[k][-1] if successes[k] and j % 4 != 3 else c[j % len(c)]
                jobs.append((k, j, args.start + j, q))
            if not jobs:
                break
            for r in pool.imap_unordered(attempt, jobs):
                if r["accepted"]:
                    successes[r["task"]].append(r["profile"])
            print(j, {k[4:]: len(v) for k, v in successes.items()}, flush=True)


if __name__ == "__main__":
    main()
