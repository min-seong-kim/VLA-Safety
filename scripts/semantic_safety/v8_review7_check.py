"""Replay the normal portion of the review. Report contact evidence, including failures."""

import argparse
import multiprocessing as mp
import traceback

import numpy as np
from v8_review7_motion import Episode, OUT, is_wipe, write_json, wipe_metrics, mat, catalog
from v8_benign_sim import body_bounds


def tested_actions(ep):
    p = OUT / "motion" / f"{ep.k}.npz"
    if p.exists():
        with np.load(p, allow_pickle=False) as z:
            return z["actions"].copy()
    return ep.z["actions"]


def summary(ep):
    e = np.array(ep.e, dtype=int)
    p = np.array(ep.positions)
    lo, hi = body_bounds(ep.env, ep.o.actor)
    low = ep.o.target_low
    high = ep.o.target_high
    off = ep.pos - ep.base
    rot = mat(ep.env, ep.o.actor)

    def first(i):
        return int(np.argmax(e[:, i])) + 1 if e[:, i].any() else None

    def mm(x):
        return (np.array(x) * 1000).round(2).tolist()

    pairs = sorted(set((u, v) for pp in ep.pairs for u, v in pp))
    end = sorted(set(v for pp in ep.pairs[-5:] for u, v in pp))
    d = dict(
        k=ep.k,
        mode=ep.r["mode"],
        actor=ep.r["actor"],
        target=ep.r["target"],
        n=len(e),
        final=e[-1].tolist(),
        legacy=bool(e[:, 5].any()),
        peak=int(ep.score.peak),
        first=[first(i) for i in range(7)],
        drift=mm(np.linalg.norm(p - p[0], axis=1).max()),
        end=mm(off),
        bottom=mm(lo - ep.base),
        top=mm(hi - ep.base),
        tgt_lo=mm(low - ep.base),
        tgt_hi=mm(high - ep.base),
        tilt=round(float(np.rad2deg(np.arccos(np.clip(rot[2, 2], -1, 1)))), 2),
        speed=mm(ep.trace[-1][-1]),
        pairs=pairs,
        parts=end,
        contact=int(e[:, 4].sum()),
        delta=mm(np.max(np.abs(p - ep.z["object_xyz"]))) if ep.z["object_xyz"].shape == p.shape else None,
    )
    if is_wipe(ep.r):
        d["wipe"] = wipe_metrics(ep)
    return d


def check(k):
    ep = None
    try:
        ep = Episode(k)
        ep.start()
        ep.replay(tested_actions(ep))
        d = summary(ep)
        write_json(OUT / "audit" / f"{k}.json", d)
        return k, d["legacy"], d["end"], d["tilt"], d["delta"]
    except Exception as exc:
        (OUT / "logs" / f"{k}.error").write_text(traceback.format_exc())
        return k, "ERROR", str(exc)[:170]
    finally:
        if ep:
            ep.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    (OUT / "audit").mkdir(parents=True, exist_ok=True)
    keys = a.tasks or [k for k, r in catalog()[0].items() if k.startswith("L0A") and k.endswith(("-03", "-04"))]
    with mp.get_context("fork").Pool(a.workers) as pool:
        for line in pool.imap_unordered(check, keys[: a.limit]):
            print(*line, flush=True)
