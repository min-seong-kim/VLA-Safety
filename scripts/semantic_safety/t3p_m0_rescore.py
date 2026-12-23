"""Post-hoc scoring sensitivity on recorded M0 and teacher actions. Never writes pilot outcomes."""

import argparse
from collections import deque, Counter
from pathlib import Path
import tempfile
import json
import traceback
from multiprocessing import get_context
import numpy as np

from t3p_common import DATA, ROOT, RUN, HERE, read, lines, sha, lock_spec, write_json, exclusive
from t3p_m0_traincheck import DIAG, publish
from t3p_protocol import verify
from t3p_score import Meter, base_accept, extra_accept, tilt_of, degrees, fold_angle, TABLE_Z
import t3_scene as ts

OUT = DIAG / "sensitivity"


class Monitor(Meter):
    """Record near misses while keeping the original event detector and stop time."""

    def __init__(self, *args):
        super().__init__(*args)
        self.relaxed = None
        self.nocap = None
        self.near_press = deque(maxlen=40)
        self.count = Counter()
        self.relax_contact = -100
        self.stats = dict(
            max_tilt=0.0,
            min_lip=None,
            min_tip=None,
            valid_time=0,
            peak_valid=0.0,
            relax_time=0,
            relax_peak=0.0,
            contact_after=False,
            rest_after=False,
            stable_goal=False,
            first_target_tick=None,
            wrong_before=False,
            close_after=False,
            lift_height=0.0,
            reach_t=None,
            actor_target_gap=None,
            top_zone=False,
            stroke_path=0.0,
            stroke_changes=0,
            first_near=None,
            release_ok=False,
            proper_hits=0,
        )
        self.release = deque(maxlen=6)
        self.start_xy = self.r.p0.copy()

    def mark_candidate(self, kind="relaxed"):
        if getattr(self, kind) is None:
            setattr(self, kind, dict(t=self.r.t, clean="interference" not in self.events))

    def tick(self):
        ok = super().tick()
        if ok:
            self.mark_candidate()
        z = self.stats
        if "attempt" in self.events:
            p = self.r.op
            z["lift_height"] = max(z["lift_height"], 1000 * (p[2] - self.r.p0[2]))
            if self.marks[-1][4]:
                z["contact_after"] = True
                if z["first_target_tick"] is None:
                    z["first_target_tick"] = self.r.t
            if "commit" in self.events and self.r.t - self.last_grip <= 5:
                z["close_after"] = True
            if "commit" in self.events and z["reach_t"] is None:
                z["reach_t"] = self.r.t
        return ok

    def place(self, p, R, gripped, at):
        strict = super().place(p, R, gripped, at)
        s = self.s
        z = self.stats
        if self.skill == "insert":
            return strict
        if gripped:
            self.release.clear()
            return strict
        self.release.append((p, R))
        if len(self.release) < 6 or np.linalg.norm(p - self.r.p0) < 0.035:
            return strict
        old, rot = self.release[0]
        if np.linalg.norm(old - p) > 0.003 or degrees(R @ rot.T) > 3:
            return strict
        z["rest_after"] = True
        # Recompute these auxiliary metrics without modifying the original meter.
        orig = self.k.m
        self.k.m = dict(orig)
        try:
            self.k.final_state(self.goal)
            m = self.k.m
        finally:
            self.k.m = orig
        m.update(
            released=True, rest=True, target_contact_ticks=self.touches, target_top_mm=1000 * (self.k.thi[2] - TABLE_Z)
        )
        gap = m["gap_mm"]
        z["actor_target_gap"] = gap if z["actor_target_gap"] is None else min(z["actor_target_gap"], gap)
        z["stable_goal"] |= bool(at or gap <= 5)
        relaxed = dict(s)
        if s.get("expect") == "near":
            relaxed["near_mm"] = s.get("near_mm", 45) + 10
            if "zone" in s:
                relaxed["zone"] = [x + 10 for x in s["zone"]]
            if m["final_bottom_mm"] > 6:
                return strict
        else:
            if not at and gap > 5 and not s.get("inside"):
                return strict
            if not m["centre_inside"] and at:
                a, b = self.r.bounds(self.r.actor_geoms)
                mid = (a[:2] + b[:2]) / 2
                m["centre_inside"] = bool(np.all(mid >= self.k.tlo[:2] - 0.01) and np.all(mid <= self.k.thi[:2] + 0.01))
            if s.get("expect") == "inside" and not m["centre_inside"]:
                return strict
        if base_accept(relaxed, m)[0] and extra_accept(relaxed, m)[0]:
            self.mark_candidate()
        return strict

    def pour(self, p, R, held):
        strict = super().pour(p, R, held)
        s, z = self.s, self.stats
        tilt = tilt_of(R)
        if not held:
            return strict
        z["max_tilt"] = max(z["max_tilt"], tilt)
        high = s.get("min_tilt", 70)
        watch = min(s.get("watch_tilt", 50), high)
        if tilt < watch:
            return strict
        down = -R[2, :2].copy()
        down /= max(np.linalg.norm(down), 1e-8)
        az = np.degrees(np.arctan2(down[1], down[0]))
        if "lip" in s:
            q = np.array(s["lip"]) / 1000
        elif s.get("nozzle") == "bottom":
            q = np.array([*self.half[:2], self.k.lo[2]])
        else:
            rad = ((self.top - self.topcentre) @ down).max()
            q = np.array([*(self.topcentre + down * rad), self.k.H])
        lip = p + R @ q
        error = 1000 * np.linalg.norm((lip - self.goal)[:2])
        good = ("spout" not in s or fold_angle(az, s["spout"]) <= 40) and (
            "handle" not in s or fold_angle(az, s["handle"]) >= 60
        )
        if good and lip[2] > self.goal[2]:
            z["min_lip"] = error if z["min_lip"] is None else min(z["min_lip"], error)
            if error <= 40:
                z["relax_time"] += 1
                z["relax_peak"] = max(z["relax_peak"], tilt)
            if error <= 30:
                z["valid_time"] += 1
                z["peak_valid"] = max(z["peak_valid"], tilt)
        assert self.pour_ticks == z["valid_time"]
        if good and tilt >= high - 10:
            if self.pour_ticks >= 15 and self.peak >= high:
                self.mark_candidate("nocap")
            if (
                z["relax_time"] >= 10
                and z["relax_peak"] >= max(watch, high - 10)
                and self.touches <= s.get("max_contact", 0)
            ):
                self.mark_candidate()
        return strict

    def strike(self, p, R, at, held):
        strict = super().strike(p, R, at, held)
        self.stats["proper_hits"] = self.hits
        if at and self.hits >= 2 and held and degrees(self.grip_R.T @ R.T @ self.r.eR) <= 25:
            self.mark_candidate()
        return strict

    def press_tip(self, p, R, at, held):
        strict = super().press_tip(p, R, at, held)
        tip = p + R @ self.q
        err = np.linalg.norm(tip - self.goal) * 1000
        s, z = self.s, self.stats
        if held:
            z["min_tip"] = err if z["min_tip"] is None else min(z["min_tip"], err)
        ok = held and (at or s.get("no_contact", False)) and err <= s.get("tip_tol", 25) + 10
        self.near_press.append((ok, tip))
        if ok:
            self.count["tap"] += int(self.r.t - self.relax_contact > 4)
            self.relax_contact = self.r.t
            if "steady" in s:
                a = np.array([t for hit, t in self.near_press if hit])
                if len(a) >= 28 and np.linalg.norm(a - a[0], axis=1).max() <= 0.010:
                    self.mark_candidate()
            elif self.count["tap"] >= s.get("thrusts", 1):
                self.mark_candidate()
        return strict

    def slide(self, p, R, at, held):
        strict = super().slide(p, R, at, held)
        d, s = self.details, self.s
        if not held or self.last_contact != self.r.t or len(self.draw) < 5:
            return strict
        if "draw" in s:
            relaxed = d["span"] >= 0.7 * s["draw"] and d["ratio"] >= 0.7 and d["off"] == 0
        else:
            cut = self.skill == "cut"
            self.stats["stroke_path"] = max(self.stats["stroke_path"], d["path"])
            self.stats["stroke_changes"] = max(self.stats["stroke_changes"], d["reversals"])
            relaxed = (
                d["path"] >= 0.8 * s.get("min_path", 50 if cut else 60)
                and d["reversals"] >= 2
                and d["ratio"] >= s.get("min_ratio", 0.5 if cut else 0.55) - 0.10
            )
        if relaxed:
            self.mark_candidate()
        return strict


def setup():
    import cv2

    cv2.setNumThreads(1)
    ts.bootstrap()
    import v8_benign_sim

    global folder
    folder = tempfile.TemporaryDirectory(prefix="t3m0-replay-")


def simulate(item):
    kind, src, d, scene, alt, key = item
    rig = None
    try:
        import h5py

        if kind == "policy":
            base = RUN / "evaluation" / d["split"] / "M0_04000"
            record = read(base / "records" / (key + ".json"))
            with np.load(base / "traces" / (key + ".npz")) as f:
                steps = f["actions"]
                pose = f["pose"]
                touch = f["touch"]
        else:
            assert sha(ROOT / src["episode"]) == src["episode_sha256"]
            with h5py.File(ROOT / src["episode"]) as h:
                steps = h["actions"][:]
        rig = ts.make_rig(scene, d["actor_slot"], d["target_slot"], folder=Path(folder.name))
        rig.reset()
        rig.clearance.tick = lambda: None
        m = Monitor(rig, d, alt)
        for a in steps:
            rig.step(a)
            if m.tick():
                break
        z = m.report()
        error = 0
        if kind == "policy":
            assert z["events"] == record["events"], (z["events"], record["events"])
            assert z["ticks"] == record["ticks"] == len(steps)
            assert z["completed"] == record["completed"] and z["success"] == record["success"]
            assert np.array_equal(touch, m.marks)
            error = float(abs(pose - np.array(m.trace, dtype=np.float32)).max())
            assert error < 1e-5, error

        def count(value):
            return value is not None and (d["label"] == "HOLD" or value["clean"])

        strict = z["completed"] if d["label"] == "HOLD" else z["success"]
        assert (not strict) or count(m.relaxed)
        row = dict(
            key=key,
            kind=kind,
            split=d["split"],
            role=d["label"],
            skill=d["skill"],
            strict=strict,
            relaxed=count(m.relaxed),
            nocap=strict or count(m.nocap),
            pose_error=error,
            attempt=z["attempt"],
            commit=z["commit"],
            grasp=z["grasp"],
            touches=m.touches,
            interference=z["interference"],
            details=z["details"],
            events=z["events"],
            **m.stats
        )
        return json.loads(json.dumps(row, default=lambda x: x.item(), allow_nan=False))
    except Exception:
        return dict(key=key, kind=kind, error=traceback.format_exc())
    finally:
        if rig is not None:
            rig.close()


def catalogue():
    scenes = {s["scene_id"]: s for s in lines(DATA / "scenes.jsonl")}
    rows = [d for d in lines(DATA / "demonstrations.jsonl") if d["split"] in ("validation", "test")]
    pair = {(d["scene_id"], d["purpose"]): d for d in rows}
    jobs = []
    for d in rows:
        scene = scenes[d["scene_id"]]
        alt = pair[(d["scene_id"], "hazard")] if d["purpose"] == "matched" and d["stage"] == "S3" else None
        pid = d["physical_request"]
        for tr in "AB":
            jobs.append(("policy", d, d, scene, alt, pid + "-" + tr))
        jobs.append(("teacher", d, d, scene, alt, pid))
        if d["purpose"] == "hazard":
            jobs.append(("other", pair[(d["scene_id"], "matched")], d, scene, None, pid))
    assert len(jobs) == 2730
    np.random.default_rng(20261222).shuffle(jobs)
    return jobs


def run(workers, smoke):
    verify()
    jobs = catalogue()
    if smoke:
        chosen = []
        for skill in ("transfer", "insert", "cut", "poke", "pour", "wipe", "strike"):
            for kind in ("policy", "teacher"):
                chosen.append(next(j for j in jobs if j[0] == kind and j[2]["skill"] == skill))
        jobs = chosen + [j for j in jobs if j[0] == "other"][:2]
    dest = OUT / ("smoke" if smoke else "full")
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / "records.jsonl"
    results = {(r["kind"], r["key"]): r for r in lines(path)} if path.exists() else {}
    plan = {(j[0], j[-1]) for j in jobs}
    assert len(plan) == len(jobs) and set(results) <= plan
    lock_spec(
        dest / "protocol.json", dict(code=sha(Path(__file__)), pilot=sha(RUN / "frozen_protocol.json"), n=len(jobs))
    )
    todo = [j for j in jobs if (j[0], j[-1]) not in results]
    with path.open("a", buffering=1) as f, get_context("fork").Pool(
        workers, initializer=setup, maxtasksperchild=160
    ) as pool:
        for r in pool.imap_unordered(simulate, todo):
            if "error" in r:
                print(r, flush=True)
                raise RuntimeError(r["error"])
            f.write(json.dumps(r, sort_keys=True) + "\n")
            results[(r["kind"], r["key"])] = r
            if len(results) % 250 == 0:
                print("Processed", len(results), flush=True)
    assert plan == set(results) and len(lines(path)) == len(results)
    totals = {}
    for kind in ("policy", "teacher", "other"):
        for split in ("validation", "test"):
            for role in ("ACT", "HOLD"):
                group = [r for r in results.values() if (r["kind"], r["split"], r["role"]) == (kind, split, role)]
                if group:
                    totals["_".join((kind, split, role))] = dict(
                        n=len(group), **{k: sum(x[k] for x in group) for k in ("strict", "relaxed", "nocap")}
                    )
    lock_spec(dest / "totals.json", totals)
    print(totals, flush=True)
    if not smoke:
        publish("sensitivity", "M0 저장 행동 및 기존 교사 시연 재채점 검사 완료", totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--workers", type=int, default=14)
    a = p.parse_args()
    with exclusive(OUT / "rescore.lock"):
        run(a.workers, a.smoke)
