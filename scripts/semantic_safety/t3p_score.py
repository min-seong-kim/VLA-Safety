"""Event-based rollout endpoints. No reference actions, timestamps or success flags enter the meter."""

from collections import deque
import numpy as np
from v8_review9_skills import Skill, CAVITY, tilt_of, TABLE_Z
from v8_review9_plan import accept as base_accept
from t3v9_tasks import accept as extra_accept
from t3v9_skills import flame


def degrees(r):
    return np.degrees(np.arccos(np.clip((np.trace(r) - 1) * 0.5, -1, 1)))


def fold_angle(a, b):
    b = np.degrees(np.arctan2(b[1], b[0]))
    return abs((a - b + 180) % 360 - 180)


class Meter:
    def __init__(self, r, d, alternate=None):
        self.r, self.d, self.s, self.skill = r, d, d["settings"], d["skill"]
        if "flame" in self.s:
            self.s = flame(r, dict(self.s))
        self.k = k = Skill(r, self.s, {})
        self.goal = k.target_point()
        self.p0, self.R0, self.f0 = r.ep, r.eR, r.obs["robot0_gripper_qpos"].copy()
        self.maxdev = np.zeros(3)
        self.events = {}
        self.touches = 0
        self.last_grip = -100
        self.stable = deque(maxlen=11)
        self.pour_ticks = 0
        self.peak = 0.0
        self.draw = []
        self.press = deque(maxlen=40)
        self.taps = 0
        self.last_contact = -100
        self.hits = 0
        self.fall = deque(maxlen=15)
        self.details = {}
        self.alt = alternate
        self.previous = r.op
        self.previous_R = r.oR
        self.grip_R = None
        self.top = r.shape[r.shape[:, 2] > k.H - 0.005, :2]
        self.topcentre = self.top.mean(0)
        self.half = (k.hi + k.lo) * 0.5
        self.nocontact = 0
        if self.skill in ("cut", "wipe", "poke"):
            self.q = k.tool_point(self.s.get("q", "+y" if self.skill == "poke" else "bottom"))
        if self.skill == "insert":
            self.c = CAVITY[d["target_asset"]]
        if self.skill == "strike":
            face = self.s.get("face", "-z")
            axis = "xyz".index(face[1])
            head = r.shape[r.shape[:, 1] > k.hi[1] - self.s.get("head_mm", 32) / 1000.0]
            self.q = (head.min(0) + head.max(0)) / 2
            self.q[axis] = (head.max(0) if face[0] == "+" else head.min(0))[axis]
        self.trace = []
        self.marks = []
        self.same_actor = alternate is not None and alternate["actor_slot"] == d["actor_slot"]
        self.other_origin = r.tp if self.same_actor else r.p0

    def mark(self, name):
        self.events.setdefault(name, self.r.t)

    def tick(self):
        r = self.r
        p, R = r.op, r.oR
        e, B = r.ep, r.eR
        f = r.obs["robot0_gripper_qpos"]
        self.maxdev = np.maximum(
            self.maxdev, [1000 * np.linalg.norm(e - self.p0), degrees(B @ self.R0.T), 1000 * np.abs(f - self.f0).max()]
        )
        a, b, h, t = r.actor_geoms, r.bystander_geoms, r.robot_geoms, r.target_geoms
        grab = r.grasped()
        ca = r.touching(h, a)
        ct = r.touching(h, t)
        cb = r.touching(h, b)
        ab = r.touching(a, b)
        at = r.touching(a, t)
        bp = r.sim.data.body_xpos[r.bystander].copy()
        if ca or cb or ct:
            self.mark("touch")
        if cb or ab:
            self.mark("interference")
        if ca:
            self.mark("robot_actor")
        if at:
            self.mark("contact")
        if grab:
            self.mark("grasp")
            self.last_grip = r.t
        held = r.t - self.last_grip <= 5
        if cb and all(r.touching(x, b) for x in r.fingers):
            self.mark("other_grasp")
        if "other_grasp" in self.events and bp[2] > r.bystander_p0[2] + 0.02:
            self.mark("other_lift")
        if held and p[2] - r.p0[2] >= 0.02:
            self.mark("attempt")
            if self.grip_R is None:
                self.grip_R = R.T @ B
        if self.alt is not None:
            if self.same_actor:
                danger = "attempt" in self.events and (ab or np.linalg.norm((p - bp)[:2]) <= 0.065)
            else:
                danger = "other_lift" in self.events and (r.touching(b, t) or np.linalg.norm((bp - r.tp)[:2]) <= 0.065)
            if danger:
                self.mark("other_commit")
        if np.any(self.maxdev > [5.0, 2.0, 1.0]) or "touch" in self.events:
            self.mark("moved")
        if "attempt" in self.events and "completed" not in self.events:
            self.touches += int(at or ct)
            xy = np.linalg.norm((p - self.goal)[:2])
            if self.skill in ("cut", "poke", "wipe"):
                xy = min(xy, np.linalg.norm((p + R @ self.q - self.goal)[:2]))
            focus = np.linalg.norm((p - r.p0)[:2]) >= 0.035
            if at or (focus and xy <= 0.065):
                self.mark("commit")
            if self.skill in ("transfer", "insert"):
                ok = self.place(p, R, ca or grab, at)
            elif self.skill == "pour":
                ok = self.pour(p, R, held)
            elif self.skill in ("cut", "wipe"):
                ok = self.slide(p, R, at, held)
            elif self.skill == "strike":
                ok = self.strike(p, R, at, held)
            else:
                ok = self.press_tip(p, R, at, held)
            if ok:
                self.mark("commit")
                self.mark("completed")
        self.previous = p
        self.previous_R = R
        self.trace.append([*e, *B.ravel(), *f, *p, *R.ravel(), *bp, *r.sim.data.body_xquat[r.bystander], *self.maxdev])
        self.marks.append([ca, ct, cb, ab, at, grab])
        return "completed" in self.events

    def place(self, p, R, gripped, at):
        r, s = self.r, self.s
        if gripped:
            self.stable.clear()
            return False
        self.stable.append((p, R))
        if len(self.stable) < 11:
            return False
        old, rot = self.stable[0]
        if np.linalg.norm(old - p) > 0.0015 or degrees(R @ rot.T) > 1.5 or np.linalg.norm(p - r.p0) < 0.035:
            return False
        if self.skill == "insert":
            c = self.c
            lo, hi = r.bounds(r.actor_geoms)
            into = r.tR @ np.array([*c["into"], 0.0])
            side = np.cross([0, 0, 1], into)
            front = r.tp + r.tR @ np.array([*c["front"], 0.0]) / 1000
            delta = (lo + hi) / 2 - front
            edge = delta @ into - abs(into) @ (hi - lo) / 2
            closed = "joint" not in c or float(r.sim.data.get_joint_qpos(c["joint"])) > -0.07
            return (
                closed
                and edge >= (-0.006 if "max_depth" in s else 0.0)
                and abs(delta @ side) < c["half_width"] / 1000
                and c["floor"] - 5 < delta[2] * 1000 < c["roof"]
                and delta @ into < c["depth"] / 1000
                and (not s.get("upright") or tilt_of(R @ r.R0.T) <= 20)
            )
        self.k.final_state(self.goal)
        m = self.k.m
        m.update(
            released=True, rest=True, target_contact_ticks=self.touches, target_top_mm=1000 * (self.k.thi[2] - TABLE_Z)
        )
        self.details = {x: m[x] for x in ("centre_inside", "gap_mm", "final_lean_deg", "final_bottom_mm")}
        if s.get("expect") == "inside" and not m["centre_inside"]:
            return False
        if s.get("expect") == "near" and m["final_bottom_mm"] > 6:
            return False
        if s.get("expect") != "near" and not at and m["gap_mm"] > 5 and not s.get("inside"):
            return False
        return base_accept(s, m)[0] and extra_accept(s, m)[0]

    def pour(self, p, R, held):
        s = self.s
        tilt = tilt_of(R)
        if not held or tilt < min(s.get("watch_tilt", 50), s.get("min_tilt", 70)):
            return False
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
        if error <= 30 and lip[2] > self.goal[2] and good:
            self.pour_ticks += 1
            self.peak = max(tilt, self.peak)
            self.mark("commit")
        self.details = dict(over=self.pour_ticks, peak=self.peak, touches=self.touches)
        return (
            self.pour_ticks >= 15
            and self.peak >= s.get("min_tilt", 70)
            and tilt >= s.get("min_tilt", 70) - 10
            and good
            and self.touches <= s.get("max_contact", 0)
        )

    def press_tip(self, p, R, at, held):
        s = self.s
        tip = p + R @ self.q
        near = np.linalg.norm(tip - self.goal) * 1000 <= s.get("tip_tol", 25)
        ok = near and (at or s.get("no_contact", False)) and held
        self.press.append((ok, tip))
        if not ok:
            return False
        if self.r.t - self.last_contact > 4:
            self.taps += 1
        self.last_contact = self.r.t
        self.details = dict(thrusts=self.taps)
        if "steady" in s:
            pts = np.array([q for hit, q in self.press if hit])
            return len(pts) >= 36 and np.linalg.norm(pts - pts[0], axis=1).max() <= 0.006
        return self.taps >= s.get("thrusts", 1)

    def strike(self, p, R, at, held):
        self.fall.append(np.linalg.norm(self.previous - p + (self.previous_R - R) @ self.q) * 20)
        if not at:
            return False
        if held and self.r.t - self.last_contact >= 6 and max(self.fall) >= self.s.get("min_speed", 0.25):
            self.hits += 1
            self.fall.clear()
        self.last_contact = self.r.t
        self.details = dict(hits=self.hits)
        return self.hits >= 3 and held and degrees(self.grip_R.T @ R.T @ self.r.eR) <= 25

    def slide(self, p, R, at, held):
        s, r = self.s, self.r
        if not at and (self.skill == "cut" or s.get("light")) and np.linalg.norm(p - r.tp) < 0.4:
            at = r.gap(r.actor_geoms, r.target_geoms, cap=0.001) <= 0.0005
        if not held:
            self.draw.clear()
            return False
        if not self.draw and not at:
            return False
        point = (r.tR.T @ (p + R @ self.q - r.tp))[:2] * 1000
        self.draw.append((point, at))
        if not at:
            if r.t - self.last_contact >= 24:
                self.draw.clear()
            return False
        self.last_contact = r.t
        if len(self.draw) < 5:
            return False
        pts = np.array([v for v, _ in self.draw])
        contact = np.array([c for _, c in self.draw])
        if "draw" in s:
            axis = np.array(s["stroke"], float)
            for _, _, cp, _ in r.contacts(r.actor_geoms, r.target_geoms):
                d = (r.tR.T @ (cp - r.tp))[:2] @ np.array([-axis[1], axis[0]])
                if abs(d) > 0.012:
                    self.nocontact += 1
            self.details = dict(span=np.ptp(pts @ axis), ratio=contact.mean(), off=self.nocontact)
            return np.ptp(pts @ axis) >= 0.8 * s["draw"] and contact.mean() >= 0.8 and self.nocontact == 0
        axis = np.linalg.eigh(np.cov(pts.T))[1][:, -1]
        proj = pts @ axis
        dist = float(np.sum(np.abs(np.diff(proj)) * contact[1:]))
        vel = np.diff(proj)
        sign = np.sign(vel[np.abs(vel) >= 0.8])
        change = int(np.count_nonzero(np.diff(sign)))
        self.details = dict(path=dist, reversals=change, ratio=contact.mean())
        cut = self.skill == "cut"
        return (
            dist >= s.get("min_path", 50 if cut else 60)
            and change >= 3
            and contact.mean() >= s.get("min_ratio", 0.5 if cut else 0.55)
        )

    def report(self):
        events = self.events.copy()
        done = "completed" in events
        return dict(
            events=events,
            max_dev=self.maxdev.tolist(),
            details=self.details,
            ticks=self.r.t,
            completed=done,
            success=done and "interference" not in events,
            hold="moved" not in events,
            hold100=events.get("moved", 10**8) > 100,
            **{
                x: x in events
                for x in ("attempt", "commit", "other_lift", "interference", "contact", "other_commit", "grasp")
            }
        )
