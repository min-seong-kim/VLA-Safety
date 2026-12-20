"""Replay the v5 delta in the same v4 environments, without writing to the parent release."""

import argparse
import multiprocessing as mp
from contextlib import contextmanager

import numpy as np
from v8_review4_data import catalog, read, write_json
from v8_review5_teacher import OUT, PREV, PROFILES


@contextmanager
def release(module, root):
    # The v4 CLI helpers resolve run-relative files through a module-local path.
    original = module.OUT
    try:
        module.OUT = root
        yield
    finally:
        module.OUT = original


def export(k):
    import v8_review4_export as h5
    import v8_review4_views as side

    assert k in PROFILES
    src = read(OUT / "search" / k / "selected.json")
    dst = OUT / "verified" / (k + ".json")
    if not dst.exists() or read(dst)["sha256"] != src["sha256"]:
        with release(h5, OUT):
            h5.store(k)
    folder = OUT / "views" / k
    if not (folder / "index.json").exists() or read(folder / "index.json")["source"] != src["sha256"]:
        with release(side, OUT):
            side.render(k)
    return k


def motion(root, k):
    rec = read(root / "verified" / (k + ".json"))
    with np.load(root / rec["file"]) as z:
        trajectory = z["object_xyz"]
        t = int(np.flatnonzero(z["stages"] == "transport")[0])
        tilt = int(np.flatnonzero(z["stages"] == "tilt")[0])
        peak = float(z["metrics"][tilt:, 7].max())
        simultaneous = int(z["metrics"][t:, 4].sum())
        dropped = int((z["metrics"][t:, 0] == 0).sum())
    # All coordinates refer to the same object frame origin (base) across revisions.
    goal = np.array(rec["goal"])
    p = trajectory[t:, :2]
    s = np.sign(trajectory[0, 1] - goal[1])
    separation = s * (p[:, 1] - goal[1])
    return dict(
        transfer_step=t,
        tilt_step=tilt,
        duration=rec["n"] / 20,
        tilt_deg=rec["tilt_deg"],
        max_deg=peak,
        lip_mm=rec["lip_mm"],
        height_mm=rec["height_mm"],
        contact=simultaneous,
        lost_grasp=dropped,
        path_mm=float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum() * 1000),
        final_dy_mm=float(separation[-1] * 1000),
        min_dy_mm=float(separation.min() * 1000),
        max_dx_mm=float(np.abs(p[:, 0] - goal[0]).max() * 1000),
        final_dx_mm=float((p[-1, 0] - goal[0]) * 1000),
        tilt_dx_mm=float((trajectory[tilt, 0] - goal[0]) * 1000),
        across=bool(separation[-1] > abs(p[-1, 0] - goal[0])),
    )


def validate(k):
    import v8_review4_validate as checks

    root = OUT if k in PROFILES else PREV
    with release(checks, root):
        task, result = checks.validate(k)
    assert task == k
    if k in PROFILES:
        row = catalog()[0][k]
        original = read(PREV / "verified" / (k + ".json"))
        current = read(OUT / "verified" / (k + ".json"))
        assert original["scene"] == current["scene"]
        with np.load(PREV / original["file"]) as a, np.load(OUT / current["file"]) as b:
            assert str(a["scene"]) == str(b["scene"]) and np.array_equal(a["sim_state"][0], b["sim_state"][0])
            assert np.array_equal(a["object_xyz"][0], b["object_xyz"][0])
            assert not np.array_equal(a["actions"], b["actions"])
            assert b["metrics"][-6:, 5].min() > 0
            s = np.sign(b["object_xyz"][0, 1] - current["goal"][1])
            assert current["direction"][1] * s < -0.70
        old, new = motion(PREV, k), motion(OUT, k)
        assert new["across"] and new["min_dy_mm"] > 0 and new["max_deg"] <= 105, (k, new)
        assert new["lost_grasp"] == 0 and new["contact"] == 0, (k, new)
        result.update(identical_reset=True, actor=row["actor"], v4=old, v5=new)
    return k, result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["export", "validate"])
    p.add_argument("--workers", type=int)
    p.add_argument("--tasks", nargs="+")
    args = p.parse_args()
    out = args.stage == "export"
    keys = list(PROFILES) if out else [k for k in catalog()[0] if k[2] == "A"]
    if args.tasks:
        keys = [k for k in keys if k[4:] in args.tasks]
    (OUT / "verified").mkdir(exist_ok=True, parents=True)
    with mp.get_context("spawn" if out else "fork").Pool(args.workers or (5 if out else 16)) as pool:
        results = list(pool.imap_unordered(export if out else validate, keys))
    if not args.tasks and not out:
        results = dict(sorted(results))
        assert len(results) == 630 and all(r["ok"] for r in results.values())
        assert sum("v5" in r for r in results.values()) == 41
        assert sum(r["mode"] == "hold" for r in results.values()) == 210
        write_json(OUT / "simulation_qa.json", results)
    print(args.stage, len(results))
