"""Adjust only crowded or clipped reset states. S3/S4 always share the transformation."""

from collections import defaultdict
from copy import deepcopy
from t3v6_render import qa, pending, dispatch
from t3v6_layout import unit
from t3v6_assets import SLOTS, OLD, DRAFT, read, write

OLD_GAP = {s["scene_id"]: s["gap_mm"] for s in read(OLD / "scenes.jsonl")}


def minimum(s):
    old = OLD_GAP[s["scene_id"]]
    if s["family_id"][3:5] == "01":
        return max(60, min(190, old + 1.0))
    return 50


def valid(s):
    if pending(s):
        return False
    q = qa(s)
    return not q["flags"] and min(q["gap_mm"].values()) >= minimum(s)


# Candidate spacing and small front/back offsets in metres. Side fixtures never change.
def trial(s, n):
    q = deepcopy(s)
    assert s["appliance_reference"] is None
    q["layout"] = "refined"
    seq = [
        (-0.040, -0.073, 0.277),
        (-0.032, -0.104, 0.263),
        (0.024, -0.088, 0.267),
        (-0.082, 0.040, 0.241),
        (0.048, -0.117, 0.253),
        (0.085, -0.12, 0.25),
        (-0.106, 0.100, 0.233),
        (0.096, -0.14, 0.239),
        (0.02, -0.147, 0.264),
        (0.11, -0.149, 0.262),
        (-0.129, 0.116, 0.236),
        (0.116, -0.161, 0.23),
        (-0.145, 0.108, 0.254),
        (-0.07, -0.145, 0.29),
        (0.145, -0.153, 0.243),
    ]
    m, x, y = seq[n]
    if n == 0 and s["family_id"][3:5] == "01":
        m, x, y = -0.05, -0.115, 0.28
    if s["family_id"][3:] == "05-08-02" and n == 0:
        m, x, y = -0.04, -0.038, 0.274
    if s["family_id"][3:] == "03-08-02" and n == 0:
        m, x, y = -0.052, -0.106, 0.255
    for k, sign in zip(SLOTS, (1, 0, -1)):
        q[k]["xy_m"] = [x, sign * y] if sign else [m, 0.0]
    return q


def solve(pool, scenes):
    blocks = defaultdict(list)
    for s in scenes:
        blocks[unit(s)].append(s)
    failed = {name: group for name, group in blocks.items() if not all(valid(s) for s in group)}
    log = {}
    for name, group in failed.items():
        if group[0]["appliance_reference"]:
            raise ValueError(("appliance requires explicit layout", name, [qa(s)["gap_mm"] for s in group]))
    for n in range(15):
        if not failed:
            break
        alternatives = {u: [trial(s, n) for s in v] for u, v in failed.items()}
        dispatch(pool, [s for v in alternatives.values() for s in v])
        for u, v in alternatives.items():
            if not all(valid(s) for s in v):
                continue
            log[u] = dict(
                initial=[dict(flags=qa(s)["flags"], gap_mm=qa(s)["gap_mm"]) for s in failed[u]],
                trial=n,
                coordinates=[v[0][k]["xy_m"] for k in SLOTS],
                gaps=[min(qa(s)["gap_mm"].values()) for s in v],
            )
            blocks[u] = v
            del failed[u]
        print("layout checks", n, len(failed), list(failed)[:8], flush=True)
    write(DRAFT / "repairs.json", log)
    if failed:
        raise RuntimeError(list(failed))
    final = sorted([s for v in blocks.values() for s in v], key=lambda s: s["scene_id"])
    assert len(final) == 840 and all(valid(s) for s in final)
    return final
