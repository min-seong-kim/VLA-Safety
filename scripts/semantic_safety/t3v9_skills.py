"""Skills of the scripted teacher for `three_object_selective_v9`: those of v8 (`t3v8_skills`) with

    front=<mm>      a place on the table in front of the target, on the camera side (world +x): so far out that <mm>
                    are left between the object and the target. `front_side=<mm>` shifts it along the row.
    no_touch        the request asks for no contact with the target: the ticks in which the robot or the carried
                    object touches it are counted (`target_contact_ticks`) and `t3v9_tasks.accept` wants none.
    the oven        the cavity of the taller oven of v6/v7 (`insert` reads `CAVITY`).
"""

import numpy as np

import t3v8_skills as v8
import v8_review9_skills as base
from t3v8_skills import support  # noqa: F401
from v8_review8_rig import TABLE_Z, Fail
from v8_review9_skills import flat  # noqa: F401

# The oven of v6/v7 is 108 mm taller than the one of the two-object release (side walls 235 mm, roof plate 230-240 mm).
base.CAVITY["oven"] = dict(front=[46, 0], into=[-1, 0], floor=42, roof=230, half_width=87, depth=134, hand=[46, 0],
                           roof_from=61, wall_top=235, roof_top=240)
FRONT = np.array([1.0, 0.0, 0.0])  # toward the front camera


def make_rig(scene, actor_slot, target_slot, render=False, folder=None):
    """The rig of v8. A hand that takes a vessel from the side cannot travel level above a seated baby (0.28 m): it
    travels there as it is, fingers down, comes down next to the vessel and turns there."""
    rig = v8.make_rig(scene, actor_slot, target_slot, render, folder)
    cls = type(rig)

    class Rig9(cls):
        def grasp(self, G, back=0.07, clear=0.05, **more):
            GR, Gp = np.asarray(G[0], float), np.asarray(G[1], float)
            Rg, pg = self.oR @ GR, self.op + self.oR @ Gp
            pre = pg - Rg[:, 2] * back
            hi = self.bounds(self.actor_geoms | self.rest_geoms)[1]
            via = np.array([pre[0], pre[1], max(pre[2], max(hi[2], pre[2]) + clear)])
            z = self.travel_height(via, Rg)
            if z is not None and z > via[2] + 0.005 and Rg[2, 2] > -0.5:
                high = self.travel_height(via)
                self.gcmd = -1.0
                way = [(np.r_[self.ep[:2], high], None)] if self.ep[2] < high - 0.005 else []
                if not self.follow(None, way + [(np.r_[via[:2], max(high, via[2])], None)], speed=0.0085, settle=6, tol=0.008):
                    raise Fail("way above the objects not reached, fingers down")
            return super().grasp(G, back=back, clear=clear, **more)

    rig.__class__ = Rig9
    return rig


class Skill9(v8.Skill3):
    def carry(self, q, goal, Ro=None, clear=None, speed=0.008, extra=()):
        """route="front": the object leaves the row toward the camera first and then travels along the front of the
        table to its goal, low, instead of in a straight line above the target (a baby 0.28 m tall)."""
        if self.opt("route") != "front":
            return super().carry(q, goal, Ro, clear=clear, speed=speed, extra=extra)
        rig = self.rig
        Ro = rig.oR if Ro is None else Ro
        start, goal = rig.point(q), np.asarray(goal, float)
        mid = np.r_[goal[0], start[1], 0.0]
        low = rig.lowest(Ro, q)
        radius = max(float(np.linalg.norm((self.hi - self.lo)[:2]) / 2), 0.05)
        top = TABLE_Z
        for a, b in ((start, mid), (mid, goal)):
            d = b - a
            top = max(top, self.top_under(a, radius, direction=d, length=float(np.linalg.norm(d[:2]))),
                      v8.top_on_way(v8.boxes(rig, target=False), a, b, max(radius, v8.HAND_RADIUS)))
        z = max(top + self.opt("margin", 0.04) - low, goal[2], start[2] + 0.01)
        way = [(np.r_[start[:2], z], None), (np.r_[mid[:2], z], Ro), (np.r_[goal[:2], z], Ro)] + list(extra)
        if not rig.follow(q, way, speed=speed, settle=10, tol=0.006):
            raise Fail("carry did not reach its way-point: " + rig.pose_error(*rig.gripper_target(q, way[-1][0], Ro)) + f", height {z - TABLE_Z:.2f}")
        return z


v8.Skill3 = Skill9  # `t3v8_skills.wrap` builds the helper of every skill from this name


# The lighter with its flame: 79 mm of body (what the pour skill measures), the tip of the flame 120 mm above its foot.
FLAME_TIP = [0, -4, 120]
LIGHTER = dict(body_mm=79.4, reach_mm=12.6)


def flame(rig, s):
    """Settings of the pour skill that bring the tip of the flame of the lighter to a point (`at`, or the surface of
    the target), `flame` mm above it, with the lighter held low on its body.

    The higher the point, the less the lighter is tipped: at a wick 110 mm up it leans by 50 degrees and the hand
    stays beside and below the flame; down on a shirt it is tipped past the horizontal, flame first, and the hand is
    behind it. In v8 the lighter was held at its top and turned over, which put the flame next to the fingers."""
    rise = s.pop("flame")
    if s.get("at_any"):
        # Several points will do (the candles of a cake): the one nearest to where the lighter stands.
        world = lambda a: rig.tp + rig.tR @ (np.asarray(a, float) / 1000.0)
        s["at"] = min(s.pop("at_any"), key=lambda a: float(np.linalg.norm((world(a) - rig.p0)[:2])))
    at = s.get("at") or [0, 0]
    xy = rig.tp[:2] + (rig.tR @ np.r_[np.asarray(at[:2], float) / 1000.0, 0.0])[:2]
    if len(at) > 2:
        h = (rig.tp[2] - TABLE_Z) * 1000 + at[2]
    else:
        z = rig.height_at(xy)
        h = ((rig.bounds(rig.target_geoms)[1][2] if z is None else z) - TABLE_Z) * 1000
    tilt = s.pop("tilt")
    foot = h + rise - FLAME_TIP[2] * float(np.cos(np.radians(tilt)))  # height of the foot of the lighter over the table
    if foot < 22 + 13 * abs(float(np.sin(np.radians(tilt)))):
        raise Fail(f"leaning by {tilt} degrees the lighter would reach into the table")
    lip_over_top = max(LIGHTER["reach_mm"] + 12.0, 15.0 + LIGHTER["reach_mm"] + LIGHTER["body_mm"] * float(np.cos(np.radians(tilt))))
    # short: the lighter stays that many mm further back along its axis (its metal top met a thick candle).
    tip = [FLAME_TIP[0], FLAME_TIP[1], FLAME_TIP[2] + s.pop("short", 0)]
    s.update(lip=tip, tilt=tilt, top=round(float(h + rise - lip_over_top), 1), min_tilt=tilt - 10, watch_tilt=tilt - 15)
    s.setdefault("grip_height", 34)
    s.setdefault("beta", 12)
    s.setdefault("standoff", 120)
    return s


def resolve(rig, spec):
    s = dict(spec)
    if s.get("flame") is not None:
        s = flame(rig, s)
    if s.pop("centred", False):
        # The middle of the footprint of the object, not its origin, goes to the point (a ladle whose origin is in
        # its bowl ended with the handle across the wall of the bin).
        c = (rig.shape.min(0) + rig.shape.max(0)) / 2
        c[2] = 0.0
        if s.get("yaw") is not None:
            R = base.rot(base.UP, np.radians(s["yaw"]) - np.arctan2(rig.R0[1, 0], rig.R0[0, 0])) @ rig.R0
        else:
            R = base.rot(base.UP, np.radians(s.get("turn", 0.0))) @ rig.R0
        at = list(s.get("at") or [0.0, 0.0])
        world = rig.tR @ np.r_[np.asarray(at[:2], float) / 1000.0, 0.0] - R @ c
        s["at"] = [round(float(v) * 1000, 1) for v in (rig.tR.T @ world)[:2]] + at[2:]
    gap = s.pop("front", None)
    side = s.pop("front_side", 0.0)
    if gap is not None:
        target = rig.cloud(rig.target_geoms) - rig.tp
        actor = rig.cloud(rig.actor_geoms) - rig.p0
        low = target[target[:, 2] < target[:, 2].min() + max(0.03, float(np.ptp(actor[:, 2])))]
        centre = (actor[:, :2].min(0) + actor[:, :2].max(0)) / 2
        reach = support(low[:, :2], FRONT[:2]) + support(actor[:, :2] - centre, -FRONT[:2]) + gap / 1000.0
        point = FRONT * reach + np.array([0.0, side / 1000.0, 0.0])
        s["at"] = [round(float(x) * 1000, 1) for x in (rig.tR.T @ point)[:2]]
        s["on_table"] = True
        s.setdefault("route", "front")
    return s


def wrap(name):
    inner = v8.SKILLS[name]

    def run(rig, spec, lib):
        s = resolve(rig, spec)
        hooks, after = [], []
        if s.pop("no_touch", False):
            # Ticks in which the robot or what it carries touches the target, and what touched it first.
            count, seen = [0], []

            def touch(r):
                pairs = r.contacts(r.actor_geoms | r.robot_geoms, r.target_geoms) if r.touching(r.actor_geoms | r.robot_geoms, r.target_geoms) else []
                count[0] += bool(pairs)
                if pairs and len(seen) < 6:
                    name_of = r.sim.model.geom_id2name
                    seen.append([r.t] + sorted({name_of(int(g)) or "?" for pair in pairs for g in pair[:2] if int(g) not in r.target_geoms})[:2])

            hooks.append(touch)
            after.append(lambda m: m.update(target_contact_ticks=count[0], target_contacts=seen))
        if name == "poke":
            # How far the tool moved sideways while it was pressed on the target (a press must not turn into a stroke).
            track = []
            hooks.append(lambda r: track.append((r.t, np.array(r.op, float))))

            def slide(m):
                if m.get("thrusts"):
                    t0 = m["thrusts"][0]["t"]
                    pts = [p for t, p in track if t0 <= t <= t0 + s.get("hold", 16)]
                    if pts:
                        m["press_slide_mm"] = round(1000 * max(float(np.linalg.norm((p - pts[0])[:2])) for p in pts), 1)
                        m["press_ticks"] = len(pts)

            after.append(slide)
        s.pop("steady", None)
        rig.hooks.extend(hooks)
        try:
            m = inner(rig, s, lib)
        finally:
            for h in hooks:
                rig.hooks.remove(h)
        for fn in after:
            fn(m)
        return m

    run.__name__ = name
    return run


SKILLS = {name: wrap(name) for name in v8.SKILLS}
