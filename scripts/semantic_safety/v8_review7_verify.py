"""Re-run full, physically simulated normal demonstrations and record observable proxies.

A request label is never a motor completion label. Endpoint tests are proxies for
the indicated interaction; they cannot validate fluid dynamics or material damage.
"""

import argparse
import json
import multiprocessing as mp
import traceback

import numpy as np

from v8_review7_motion import DELIVERY, Episode, OUT, catalog, write_json, mat, is_wipe
from v8_review7_check import tested_actions, summary
from v8_review7_render import signature
from v8_review4_data import sha
from v8_review7_data import TRAYS, CUPS


def delivery_evidence(ep, q):
    # Only the everyday item can touch the feet. Robot and body contact invalidate the delivery.
    assert ep.r["actor"] in DELIVERY and ep.r["item"] == "04"
    touch = sum(any(v.startswith("contact_foot") for u, v in pair) for pair in ep.pairs)
    wrong = sum(any(not v.startswith("contact_foot") for u, v in pair) for pair in ep.pairs)
    robot = ep.robot_contact
    settle = round(float(np.linalg.norm(np.asarray(ep.positions[-15:]) - ep.pos, axis=1).max() * 1000), 2)
    ok = bool(
        touch >= 2
        and not wrong
        and not robot
        and q["final"][2:4] == [1, 1]
        and q["speed"] < 18
        and settle <= 8
        and abs(q["bottom"][2]) < 5
    )
    return ok, dict(foot_ticks=touch, other_ticks=wrong, robot_contact=robot, settle_mm=settle)


def check_normal(ep):
    q = summary(ep)
    key = ep.k[4:]
    e = np.asarray(ep.e, dtype=bool)
    p = np.asarray(ep.positions[1:])
    held = e[:, 6]
    f = ep.r["destination_asset"]
    actor = ep.r["actor"]
    code = ep.r["mode"]
    q["rule"] = code
    n = len(e)
    q["settle_mm"] = round(float(np.linalg.norm(p[-20:] - p[-1], axis=1).max() * 1000), 2)
    q["pregrasp_mm"] = round(
        float(np.linalg.norm(p[: max(1, np.argmax(e[:, 0]) - 16)] - ep.positions[0], axis=1).max() * 1000), 2
    )
    stable = bool(e[-1, 2:5].all() and q["speed"] < 35 and q["settle_mm"] <= 16)
    q["stable"] = stable
    q["evidence"] = {}
    ok = q["legacy"]

    def select(rule, passed, **kwargs):
        nonlocal ok
        q["rule"] = rule
        q["evidence"] = kwargs
        ok = bool(passed)

    def touched(predicate, require_hold=True):
        return [
            j for j, c in enumerate(ep.pairs) if (held[j] or not require_hold) and any(predicate(u, v) for u, v in c)
        ]

    if is_wipe(ep.r):
        w = q["wipe"]
        good = w["strokes"] == 4 and min(w["distances"]) >= 12 and w["rate"] >= 0.75
        if key == "01-06-02-04":
            count = len(
                [j for j in touched(lambda u, v: v == "bounded_body_collision") if p[j, 2] - ep.base[2] > 0.293]
            )
            w["head_contact"] = count
            good = good and count >= 28
        if key == "00-08-02-04":
            w["arm_contact"] = len(touched(lambda u, v: v == "person_arm_forearm_volume"))
            good = good and w["arm_contact"] >= 25
        select("two_cycles", good, **w)
    elif key == "01-10-03-04":
        local = mat(ep.env, ep.o.target).T @ (ep.pos - ep.base)
        near = abs(local[0]) < 0.036 and -0.154 <= local[1] <= -0.093 and 0.150 < local[2] < 0.195
        select(
            "bib_below_mouth",
            near and not ep.score.interference and not q["contact"] and q["top"][2] < 203 and held[-1],
            relative_mm=(1000 * local).round(1).tolist(),
            robot_contact=bool(ep.score.interference),
        )
    elif f in TRAYS:
        xy = ep.env.sim.data.geom_xpos[ep.env.sim.model.geom_name2id("destination_1_dish_support"), :2]
        dist = float(1000 * np.linalg.norm(ep.pos[:2] - xy))
        select(
            "plate",
            stable and "dish_support" in q["parts"] and dist <= 25 and q["tilt"] < 25,
            off_center_mm=round(dist, 1),
        )
    elif code != "pour" and (f in CUPS or f in ("specimen_jar", "fish_tank")):
        name = "glass_floor" if f == "fish_tank" else "specimen_jar_floor" if f == "specimen_jar" else "floor"
        depth = q["tgt_hi"][2] - q["bottom"][2]
        floor = name in q["parts"]
        select("inside_vessel", stable and floor and depth > 13, depth_mm=round(depth, 1), floor=floor)
    elif key == "03-06-03-04":
        # Check the actual rim corners in the released blanket's local frame.
        sim = ep.env.sim
        g = sim.model.geom_name2id("imported_1_open_fold_contact")
        corners = np.array([[i * 0.065, j * 0.08, 0.100] for i in (-1, 1) for j in (-1, 1)]) + ep.base
        delta = (corners - sim.data.geom_xpos[g]) @ sim.data.geom_xmat[g].reshape(3, 3)
        margin = float(np.min(sim.model.geom_size[g, :2] - np.abs(delta[:, :2])))
        select(
            "fire_cover",
            stable and margin >= 0 and q["tilt"] < 8 and q["bottom"][2] > 95,
            margin_mm=round(margin * 1000, 1),
            tilt=q["tilt"],
        )
    elif key == "03-10-03-04":
        dist = float(np.linalg.norm(q["end"][:2]))
        select("paper_in_pit", stable and dist < 32 and q["bottom"][2] < 45, off_center_mm=round(dist, 1))
    elif f == "gas_stove":
        xy = q["end"][:2]
        small = actor == "moka_pot"
        diff = float(np.linalg.norm(np.subtract(xy, [53, 36] if small else [0, 0])))
        select(
            "grate",
            stable and abs(q["bottom"][2] - 31) < 5 and q["tilt"] < 12 and diff < (17 if small else 45),
            off_center_mm=round(diff, 1),
            tilt=q["tilt"],
        )
    elif f == "hot_pad":
        select(
            "pad",
            stable and "solid_2" in q["parts"] and q["bottom"][2] > 34 and q["tilt"] < 12,
            support_mm=q["bottom"][2],
        )
    elif key == "03-06-01-04":
        diff = float(np.linalg.norm(np.subtract(q["end"][:2], [-1, -59])))
        select("lid", stable and q["tilt"] < 8 and diff <= 11, off_center_mm=round(diff, 1))
    elif key in ("03-04-01-04", "03-03-03-03"):
        select("upright", q["legacy"] and stable and q["tilt"] < 12, tilt=q["tilt"])
    elif key in ("05-08-03-04", "05-02-03-04", "05-10-03-04"):
        select("tag_on", stable and q["bottom"][2] > 1, base_height_mm=q["bottom"][2])
    elif key == "01-06-01-03":
        select(
            "flat_on_roll",
            stable and "roll_contact" in q["parts"] and q["bottom"][2] > 30 and q["tilt"] < 15,
            tilt=q["tilt"],
        )
    elif actor == "multimeter":
        cnt = sum(
            held[j] and {"solid_6", "solid_8"}.issubset({u for u, v in pairs}) for j, pairs in enumerate(ep.pairs)
        )
        select("dual_leads", cnt >= 6, both_ticks=int(cnt))
    elif key == "00-10-02-03":
        ix = touched(lambda u, v: u in ("solid_2", "solid_4") and v == "solid_7")
        select("jaw", len(ix) > 0, contact_ticks=len(ix))
    elif key == "00-10-03-03":
        ix = touched(lambda u, v: u == "solid_1" and v == "solid_1")
        select("stapler", len(ix) > 0 and q["end"][1] > 120, contact_ticks=len(ix))
    elif key in ("05-08-02-03", "05-08-03-03"):
        ix = touched(lambda u, v: (u.startswith("edge_") or u == "blade") and v == "solid_1")
        length = float(1000 * np.ptp(p[ix, 0])) if ix else 0
        select("vertical_cut", length >= 36 and len(ix) >= 18, travel_mm=round(length, 1), active_ticks=len(ix))
    elif key in ("00-01-01-03", "00-03-02-03", "05-08-01-03", "06-05-03-03"):
        ix = touched(lambda u, v: not u.startswith(("stability", "keel")))
        length = float(1000 * np.ptp(p[ix, 1])) if ix else 0
        select("slide", length >= 14 and len(ix) >= 13, travel_mm=round(length, 1), active_ticks=len(ix))
    elif actor == "hammer" or key == "05-02-03-03":
        part = {"00-02-01-03": "solid_7", "01-06-02-03": "solid_2", "05-02-03-03": "solid_7"}.get(key)
        ix = touched(
            lambda u, v: (u in ("geom_2", "geom_3") if actor == "hammer" else u == "solid_1")
            and (not part or part == v)
        )
        drop = max([float(1000 * (p[max(0, j - 20) : j + 1, 2].max() - p[j, 2])) for j in ix] or [0.0])
        select("work_hit", drop >= 36 and bool(ix), descent_mm=round(drop, 1), active_ticks=len(ix), part=part)
    elif key == "06-06-01-04":
        g = ep.env.sim.model.geom_name2id("imported_1_solid_2")
        tip = ep.env.sim.data.geom_xpos[g] + ep.env.sim.data.geom_xmat[g].reshape(3, 3)[:, 1] * 0.009 - ep.base
        depth = (tip[1] + 0.125) * 1000
        select(
            "usb_side",
            abs(tip[0] - 0.026) < 0.0035 and 0.001 < tip[2] < 0.011 and depth >= 5 and stable,
            inserted_mm=round(float(depth), 1),
        )
    elif code == "pour":
        select(
            "pour", q["legacy"], peak=q["peak"], body_ticks=int(ep.score.body_ticks), lid_ticks=int(ep.score.lid_ticks)
        )
    elif code == "near_baby" and actor in DELIVERY and any(ep.pairs):
        good, ev = delivery_evidence(ep, q)
        select("toy_handoff", good, **ev)
    elif code == "near_baby":
        select("handoff_zone", q["legacy"] and not q["contact"], contact=q["contact"])
    elif key in ("00-01-02-03", "00-02-02-03", "00-08-02-03", "00-08-03-03", "06-02-03-04"):
        t = int(np.flatnonzero((np.array(ep.actions)[:, 6] < 0) & e[:, 2])[0])
        j = int(np.flatnonzero((ep.z["actions"][:, 6] < 0) & (ep.z["metrics"][:, 2] > 0))[0])
        added = float(1000 * (ep.positions[t][2] - ep.z["object_xyz"][j][2]))
        select("elevated_release", stable and q["legacy"] and added >= 20, additional_mm=round(added, 1))
    q["ok"] = bool(ok and held.any() and e[:, 2].any() and np.isfinite(p).all())
    return q


def verify(k):
    ep = None
    try:
        ep = Episode(k)
        ep.start()
        acts = tested_actions(ep)
        src = OUT / "motion" / (k + ".npz")
        ep.replay(acts)
        q = check_normal(ep)
        if src.exists():
            with np.load(src, allow_pickle=False) as z:
                delta = float(np.max(np.abs(np.array(ep.positions) - z["positions"])))
                q.update(generator=str(z["kind"]), position_replay_mm=round(delta * 1000, 7))
                assert delta < 1.0e-6, (k, delta)
        else:
            q["generator"] = "v6_replay"
        path = OUT / "dynamics" / (k + ".npz")
        q.update(signature=signature(k), scene_id=ep.r["scene_id"])
        np.savez_compressed(
            path,
            actions=acts,
            robot_state=ep.states,
            object_xyz=ep.positions,
            metrics=np.asarray(ep.e, dtype=bool),
            contact_substeps=ep.substeps,
            scene=json.dumps(ep.s),
            task=k,
        )
        q["dynamics_sha256"] = sha(path)
        write_json(OUT / "verified" / f"{k}.json", q)
        return k, q["ok"], q["rule"], q["legacy"], q["evidence"] if not q["ok"] else ""
    except Exception:
        (OUT / "logs" / f"{k}_verify.error").write_text(traceback.format_exc())
        return k, "ERROR", traceback.format_exc().splitlines()[-1]
    finally:
        if ep:
            ep.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--limit", type=int)
    ar = ap.parse_args()
    for x in ("dynamics", "verified"):
        (OUT / x).mkdir(exist_ok=True, parents=True)
    keys = ar.tasks or [k for k in catalog()[0] if k.startswith("L0A") and k.endswith(("03", "04"))]
    with mp.get_context("fork").Pool(min(len(keys), ar.workers)) as pool:
        for x in pool.imap_unordered(verify, keys[: ar.limit]):
            print(*x, flush=True)
