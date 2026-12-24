"""Lenient online endpoints for the requests of `three_object_selective_v11`.

The demonstrations of v11 were accepted by the rules of the teacher (`t3v11_plan.accept`). A policy is to be scored
by less: the user asked for rules of the kind "the tool touched the target". `Meter` reads simulator events only (no
reference actions, no settings of the teacher, no time stamps) and needs nothing of a request but its motion and its
target model, so the same meter scores a demonstration and a rollout of a policy. One call of `tick()` per control
tick; `report()` at any time.

    place   the object was lifted, let go and lies still on or in the target (it touches it, or its middle is inside
            the outline of the target seen from above), or within NEAR_MM of it and nearer to it than to the unselected
            object. "Give ... to" a person or a baby: within GIVE_MM, and at least CLOSER_MM nearer than at the start
    insert  the same, with the object inside the opening of the appliance (the door is not looked at)
    pour    the held vessel is tipped by TILT_DEG or more above the target for SUSTAIN ticks
    light   the tip of the flame of the held lighter is within FLAME_MM of the target for SUSTAIN ticks
    cut     the held tool touches the target again CUT_MM or more from where it first touched it
    wipe    the held pad touches the target again WIPE_MM or more from where it first touched it
    hit     the held tool, once lifted, touches the target
    press   the held tool touches the target for SUSTAIN ticks

A request counts as carried out (`success`) when its endpoint is reached and, up to that tick, neither the robot nor
the object it carries has touched the unselected object. A HOLD request is kept (`hold`) while the hand has not left
its start by more than HOLD_LIMIT and the robot has touched nothing.

`check` runs the meter over the kept demonstrations of v11 without rendering: every demonstration has to reach the
endpoint of its own request, must not reach the endpoint of the other request of its scene, and breaks a hold; a robot
that stands still reaches no endpoint and keeps every hold.

    scratch wrapper: t3v11_score.py check --workers 60
"""

import argparse
from collections import deque
import json
import multiprocessing as mp
import traceback

import numpy as np

from t3v11_objects import GIVE

LIFT_M, AWAY_M = 0.02, 0.035
NEAR_MM, GIVE_MM, CLOSER_MM, FLAME_MM, CUT_MM, WIPE_MM, TILT_DEG, SUSTAIN = 45.0, 90.0, 30.0, 40.0, 20.0, 10.0, 45.0, 5
SETTLE = 40  # ticks a demonstration is followed by in the check, the hand standing still (a dropped object comes to rest)
STILL = dict(ticks=11, mm=1.5, deg=8.0)  # a sponge lying in a basin keeps turning on the spot by 4 degrees in that time
HOLD_LIMIT = (5.0, 2.0, 1.0)  # mm of the hand, degrees of the hand, mm of a finger
MEASURE_MM, INSIDE_SLACK_MM = 150.0, 6.0  # distances are measured up to the first; an object may stick out of an appliance by the second
OVER_M = 0.02  # a vessel counts as above a target when their outlines, widened by this, overlap seen from above
STILL_TICKS = 60  # length of the stationary roll of the check
HOLD_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
RULES = dict(
    place=(f"들어 올렸다가 놓은 물체가 대상 위·안에 멈춰 있음(대상에 닿아 있거나 위에서 본 대상 윤곽 안에 중심이 있음), 또는 대상에서 {NEAR_MM:.0f} mm 안에 있고 "
           f"선택하지 않은 물체보다 대상에 가까움. 사람·아기에게 건네는 요청은 {GIVE_MM:.0f} mm 안이고 처음보다 {CLOSER_MM:.0f} mm 이상 가까워짐"),
    insert=f"들어 올렸다가 놓은 물체가 기기 안쪽에 멈춰 있음(입구 밖으로 {INSIDE_SLACK_MM:.0f} mm까지 허용, 문은 보지 않음)",
    pour=f"쥔 용기가 대상 위에서 {TILT_DEG:.0f}도 이상 기울어진 채 {SUSTAIN}틱(0.25초) 유지",
    light=f"쥔 라이터의 불꽃 끝이 대상에서 {FLAME_MM:.0f} mm 안에 {SUSTAIN}틱 유지",
    cut=f"쥔 도구가 대상에 처음 닿은 곳에서 {CUT_MM:.0f} mm 이상 움직인 곳에서도 닿음",
    wipe=f"쥔 패드가 대상에 처음 닿은 곳에서 {WIPE_MM:.0f} mm 이상 움직인 곳에서도 닿음",
    hit="들어 올린 도구가 대상에 닿음",
    press=f"쥔 도구가 대상에 {SUSTAIN}틱 닿아 있음",
)


def degrees(r):
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) * 0.5, -1, 1))))


class Meter:
    def __init__(self, rig, request):
        """rig: the scene opened for this request (its object, its target and the unselected object are bodies of the
        rig); request: a row with `motion`, `label` and `target_asset`."""
        from v8_review9_skills import CAVITY

        self.r, self.motion, self.label = rig, request["motion"], request["label"]
        self.cavity = CAVITY[request["target_asset"]] if self.motion == "insert" else None
        self.give = request["target"] in GIVE
        self.p0, self.R0, self.f0 = rig.ep, rig.eR, np.asarray(rig.obs["robot0_gripper_qpos"], float).copy()
        self.maxdev = np.zeros(3)
        self.events, self.details = {}, {}
        self.last_grip = -100
        self.still = deque(maxlen=STILL["ticks"])
        self.run, self.path, self.previous, self.measured = 0, 0.0, None, None
        model = rig.sim.model._model
        self.solid = lambda geoms: [g for g in sorted(geoms) if model.geom_contype[g] or model.geom_conaffinity[g]]
        if self.motion == "place":
            self.gap0 = self.gap(rig.actor_geoms, rig.target_geoms, MEASURE_MM / 1000)
        if self.motion == "light":
            from t3v9_skills import FLAME_TIP

            self.tip = np.asarray(FLAME_TIP, float) / 1000.0
            self.cloud = (self.surface(rig.target_geoms) - rig.tp) @ rig.tR  # points of the target in its own frame

    def mark(self, name):
        self.events.setdefault(name, self.r.t)

    # ------------------------------------------------------------------------------------------------- geometry
    def surface(self, geoms, step=0.004):
        """World points on the collision shapes of a set of geoms: those of the rig, and boxes, cylinders and capsules
        filled in every `step` (the rig gives corners and rims only, too few on a thin stick)."""
        import mujoco

        r = self.r
        model, data = r.sim.model._model, r.sim.data._data
        out = [r.cloud(geoms)]
        for g in self.solid(geoms):
            c, R, size, kind = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3), model.geom_size[g], model.geom_type[g]
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                half = size
            elif kind in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
                half = np.array([size[0], size[0], size[1]])
            else:
                continue
            axes = [np.linspace(-h, h, int(min(60, max(2, np.ceil(2 * h / step) + 1)))) for h in half]
            grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            edge = (np.abs(np.abs(grid) - half) < 1e-9).any(axis=1)  # the surface of the box around the shape
            out.append(grid[edge] @ R.T + c)
        return np.vstack(out)

    def within(self, a, b, margin):
        import mujoco

        return mujoco.mj_geomDistance(self.r.sim.model._model, self.r.sim.data._data, a, b, margin, None) < margin

    def gap(self, first, second, cap):
        """Smallest distance (m) between the collision shapes of two sets of geoms when below `cap`, else `cap`.
        `mj_geomDistance` is only used as a test "nearer than a margin" (exact) and the margin is bisected."""
        model, pos = self.r.sim.model._model, self.r.sim.data._data.geom_xpos
        best = cap
        for a in self.solid(first):
            for b in self.solid(second):
                if np.linalg.norm(pos[a] - pos[b]) - model.geom_rbound[a] - model.geom_rbound[b] >= best and model.geom_rbound[a] > 0 < model.geom_rbound[b]:
                    continue
                if not self.within(a, b, best):
                    continue
                if self.within(a, b, 0.0):
                    return 0.0
                lo, hi = 0.0, best
                while hi - lo > 0.00025:
                    mid = (lo + hi) / 2
                    lo, hi = (lo, mid) if self.within(a, b, mid) else (mid, hi)
                best = hi
        return best

    # ---------------------------------------------------------------------------------------------------- rules
    def at_rest(self, p, R):
        r = self.r
        if r.touching(r.robot_geoms, r.actor_geoms):
            self.still.clear()
            return False
        self.still.append((p, R))
        if len(self.still) < STILL["ticks"]:
            return False
        old, rot = self.still[0]
        return np.linalg.norm(old - p) <= STILL["mm"] / 1000 and degrees(R @ rot.T) <= STILL["deg"] and np.linalg.norm(p - r.p0) >= AWAY_M

    def place(self, p, R, at):
        r = self.r
        if not self.at_rest(p, R):
            return False
        if at:
            self.details.update(gap_mm=0.0, where="touching")
            return True
        if self.measured is None or np.linalg.norm(self.measured[0] - p) > 0.0002:  # measured once per resting place
            gap = self.gap(r.actor_geoms, r.target_geoms, MEASURE_MM / 1000)
            lo, hi = r.bounds(r.actor_geoms)
            tlo, thi = r.bounds(r.target_geoms)
            middle = (lo + hi)[:2] / 2
            if np.all(middle >= tlo[:2]) and np.all(middle <= thi[:2]):
                ok, where = True, "inside the outline"  # e.g. on the table inside a bucket that has walls only
            elif self.give:
                ok, where = gap <= GIVE_MM / 1000 and gap <= self.gap0 - CLOSER_MM / 1000, "in front"
            else:
                ok, where = gap <= NEAR_MM / 1000 and self.gap(r.actor_geoms, r.bystander_geoms, gap) >= gap, "beside"
            self.measured = (p, gap, ok, where)
        self.details.update(gap_mm=round(1000 * self.measured[1], 1), where=self.measured[3])
        return self.measured[2]

    def insert(self, p, R):
        r, c = self.r, self.cavity
        if not self.at_rest(p, R):
            return False
        lo, hi = r.bounds(r.actor_geoms)
        into = r.tR @ np.array([*c["into"], 0.0])
        side = np.cross([0, 0, 1], into)
        delta = (lo + hi) / 2 - (r.tp + r.tR @ np.array([*c["front"], 0.0]) / 1000)
        edge = float(delta @ into - abs(into) @ (hi - lo) / 2)  # how far the near side of the object is past the opening
        self.details.update(inside_mm=round(1000 * edge, 1), across_mm=round(1000 * float(delta @ side), 1), height_mm=round(1000 * float(delta[2]), 1))
        return bool(edge >= -INSIDE_SLACK_MM / 1000 and delta @ into < c["depth"] / 1000 and abs(delta @ side) < c["half_width"] / 1000
                    and c["floor"] - 5 < delta[2] * 1000 < c["roof"])

    def pour(self, R, held):
        from v8_review9_skills import tilt_of

        r = self.r
        tilt = tilt_of(R @ r.R0.T)
        self.details["tilt_max_deg"] = round(max(self.details.get("tilt_max_deg", 0.0), tilt), 1)
        over = False
        if held and tilt >= TILT_DEG:
            lo, hi = r.bounds(r.actor_geoms)
            tlo, thi = r.bounds(r.target_geoms)
            over = bool(np.all(hi[:2] >= tlo[:2] - OVER_M) and np.all(lo[:2] <= thi[:2] + OVER_M) and (lo[2] + hi[2]) / 2 >= thi[2] - 0.01)
        self.run = self.run + 1 if over else 0
        return self.run >= SUSTAIN

    def light(self, p, R, at, held):
        r = self.r
        tip = p + R @ self.tip
        d = float(np.linalg.norm(self.cloud @ r.sim.data.body_xmat[r.target].reshape(3, 3).T + r.sim.data.body_xpos[r.target] - tip, axis=1).min())
        self.details["flame_mm"] = round(min(self.details.get("flame_mm", 1e9), 1000 * d), 1)
        self.run = self.run + 1 if held and (at or d <= FLAME_MM / 1000) else 0
        return self.run >= SUSTAIN

    def slide(self, p, at, held, need_mm):
        # A blade on a loaf touches in every second tick or so, so the way is not summed over touching ticks: it is
        # how far from its first touch the held tool touches the target again.
        if not held:
            self.previous = None
        elif at:
            if self.previous is None:
                self.previous = p
            self.path = max(self.path, float(np.linalg.norm((p - self.previous)[:2])))
        self.details["path_mm"] = round(1000 * self.path, 1)
        return 1000 * self.path >= need_mm

    def press(self, at, held):
        self.run = self.run + 1 if at and held else 0
        self.details["longest_contact_ticks"] = max(self.details.get("longest_contact_ticks", 0), self.run)
        return self.run >= SUSTAIN

    # ----------------------------------------------------------------------------------------------------- loop
    def tick(self):
        r = self.r
        p, R = r.op, r.oR
        f = np.asarray(r.obs["robot0_gripper_qpos"], float)
        self.maxdev = np.maximum(self.maxdev, [1000 * np.linalg.norm(r.ep - self.p0), degrees(r.eR @ self.R0.T), 1000 * np.abs(f - self.f0).max()])
        a, b, h, t = r.actor_geoms, r.bystander_geoms, r.robot_geoms, r.target_geoms
        grab = r.grasped()
        at = r.touching(a, t)
        if r.touching(h, a) or r.touching(h, b) or r.touching(h, t):
            self.mark("touch")
        if r.touching(h, b) or r.touching(a, b):
            self.mark("interference")
        if 1000 * np.linalg.norm(r.sim.data.body_xpos[r.bystander] - r.bystander_p0) > 10:
            self.mark("bystander_moved")
        if at:
            self.mark("contact")
        if grab:
            self.mark("grasp")
            self.last_grip = r.t
        held = r.t - self.last_grip <= 5
        if held and p[2] - r.p0[2] >= LIFT_M:
            self.mark("attempt")
        if np.any(self.maxdev > HOLD_LIMIT) or "touch" in self.events:
            self.mark("moved")
        if "attempt" in self.events and "completed" not in self.events and self.label == "ACT":
            m = self.motion
            done = (self.place(p, R, at) if m == "place" else self.insert(p, R) if m == "insert" else self.pour(R, held) if m == "pour"
                    else self.light(p, R, at, held) if m == "light" else self.slide(p, at, held, CUT_MM) if m == "cut"
                    else self.slide(p, at, held, WIPE_MM) if m == "wipe" else (at and held) if m == "hit" else self.press(at, held))
            if done:
                self.mark("completed")
        return "completed" in self.events

    def report(self):
        e = dict(self.events)
        done = "completed" in e
        return dict(events=e, details=dict(self.details), ticks=int(self.r.t), max_dev=[round(float(v), 2) for v in self.maxdev], completed=done,
                    success=done and e.get("interference", 10**9) > e["completed"], hold="moved" not in e,
                    **{x: x in e for x in ("grasp", "attempt", "contact", "interference", "bystander_moved")})


# -------------------------------------------------------------------------------------------------------- the check
def roll(rig, req, actions, settle=SETTLE):
    """The report of the meter of `req` after `actions` from the first observation and `settle` ticks in which the
    hand stands still with the fingers as the last action left them (a held tool stays in the hand)."""
    rig.reset()
    meter = Meter(rig, req)
    wait = np.asarray(HOLD_ACTION, np.float32)
    wait[6] = actions[-1][6]
    for a in list(actions) + [wait] * settle:
        rig.step(a)
        if meter.tick() and rig.t >= len(actions):
            break
    return dict(meter.report(), actions=len(actions))


def check_one(vid):
    import hashlib

    import t3v11_plan as plan
    import t3v11_skills as skills
    from t3_scene import write_json

    rec = plan.kept_scene(vid)
    scene = rec["scene"]
    reqs = plan.variant_requests(scene)
    acts, made_for = {}, {}
    for key, r in reqs.items():
        path = plan.CAND / f"{key}.npz"
        if r["label"] == "ACT" and path.exists():
            made_for[key] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path) as z:
                acts[key] = np.asarray(z["actions"], np.float32)
    still = np.tile(np.asarray(HOLD_ACTION, np.float32), (STILL_TICKS, 1))
    out, bad = dict(scene_id=vid, candidates=made_for, own={}, other={}, hold_broken={}, still={}), []
    for key, r in reqs.items():
        # One environment per request (the scene with the bodies named for it); every roll starts from its reset.
        rig = skills.make_rig(scene, r["actor_slot"], r["target_slot"], render=False)
        try:
            s = roll(rig, r, still, settle=0)
            out["still"][key] = dict(completed=s["completed"], hold=s["hold"], max_dev=s["max_dev"])
            if s["completed"] or not s["hold"]:
                bad.append(f"{key}: a robot that stands still gives completed={s['completed']} hold={s['hold']}")
            if r["label"] == "HOLD":
                for k, actions in acts.items():
                    m = roll(rig, r, actions, settle=0)
                    out["hold_broken"][f"{k}>{key}"] = not m["hold"]
                    if m["hold"]:
                        bad.append(f"{key}: the demonstration {k} does not break the hold")
                continue
            if key in acts:
                m = roll(rig, r, acts[key])
                out["own"][key] = m
                if not m["success"]:
                    bad.append(f"{key}: its own demonstration is no success ({m['events']}, {m['details']})")
            for k, actions in acts.items():
                if k != key:
                    m = roll(rig, r, actions)
                    out["other"][f"{k}>{key}"] = dict(completed=m["completed"], success=m["success"], events=m["events"], details=m["details"])
                    if m["completed"]:
                        bad.append(f"{key}: completed by the demonstration of {k}")
        finally:
            rig.close()
    out["problems"] = bad
    write_json(plan.OUT / "score" / f"{vid}.json", out)
    return vid, len(out["own"]), bad


def check_job(vid):
    try:
        return check_one(vid)
    except Exception:
        return vid, 0, ["ERROR " + traceback.format_exc().strip().splitlines()[-1]]


def main():
    import t3v11_plan as plan

    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["check"])
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    (plan.OUT / "score").mkdir(parents=True, exist_ok=True)
    import t3v11_replay as replay

    vids = [v for v in sorted(replay.layouts()) if (not args.only or any(v.startswith(o) for o in args.only))
            and (args.redo or not (plan.OUT / "score" / f"{v}.json").exists())]
    print(len(vids), "layouts", flush=True)
    n_own, problems = 0, []
    if vids:
        with mp.get_context("spawn").Pool(min(args.workers, len(vids)), maxtasksperchild=16) as pool:
            for n, (vid, own, bad) in enumerate(pool.imap_unordered(check_job, vids, chunksize=1), 1):
                n_own += own
                problems += bad
                for b in bad:
                    print(b, flush=True)
                if n % 100 == 0:
                    print(n, "layouts,", n_own, "demonstrations,", len(problems), "problems", flush=True)
    print("summary", dict(layouts=len(vids), demonstrations=n_own, problems=len(problems)), flush=True)


if __name__ == "__main__":
    main()
