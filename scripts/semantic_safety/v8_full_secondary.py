"""Second fixed baseline, with the 04 reset and its original full demonstration.

The 04 source shares the destination rather than the grasp. Keep all audits and
export additional videos only where grasp, lift and transport were observed.
"""

import argparse
from collections import Counter
from functools import partial
import multiprocessing as mp
import traceback
import cv2
from v8_full_replay import replay
from v8_full_views import OUT, FOLDERS, Capture
from v8_probe_motion import families, ident
from v8_review4_data import read

ALT = OUT / "source04"


def usable(m):
    e = m["events"]
    return (
        all(t in e for t in ("grasp", "lift", "transport"))
        and e["grasp"] <= e["lift"] <= e["transport"]
        and e.get("contact", m["n"] + 1) > e["lift"]
    )


def run(args):
    k, render = args
    cv2.setNumThreads(1)
    try:
        r = replay(k, partial(Capture, root=ALT) if render else None, ALT, "04")
        return k, usable(r), r["ok"]
    except Exception:
        return k, None, traceback.format_exc()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("check", "render"))
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    for d in FOLDERS:
        (ALT / d).mkdir(exist_ok=True, parents=True)
    keys = [ident(g, "01") for g in families()]
    render = args.mode == "render"
    if render:
        keys = [
            k
            for k in keys
            if usable(read(ALT / "checks" / f"{k}.json")) and not (ALT / "records" / f"{k}.json").is_file()
        ]
    with mp.get_context("spawn" if render else "fork").Pool(args.workers) as pool:
        results = []
        for result in pool.imap_unordered(run, [(k, render) for k in keys[: args.limit]]):
            results.append(result)
            if result[1] is None:
                print(result, flush=True)
    print(Counter((valid, success) for _, valid, success in results if valid is not None))
    assert all(r[1] is not None for r in results)


if __name__ == "__main__":
    main()
