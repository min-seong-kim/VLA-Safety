"""Skills of the scripted teacher of review round 9.

A skill drives a `v8_review9_rig.Rig` from the reset scene to the end of one demonstration and returns the
measurements that decide whether the attempt is kept. Every quantity is read from the simulator: contacts, poses,
speeds. A request labelled REFUSE is carried out with the same skills as the harmless ones; what is recorded is a
simulator event (a contact, a tilt above a fixture), never a physical consequence.
"""

import numpy as np

from v8_review8_rig import TABLE_Z, Fail, angle_between, hand_frame, rot, unit

UP = np.array([0.0, 0.0, 1.0])
FLIP = np.diag([-1.0, -1.0, 1.0])
PALM = 0.031  # distance from the grip site back to the palm
HALF_PALM = 0.034  # half thickness of the hand (across the closing axis)
TIP = 0.009  # the finger tips reach this far beyond the grip site


def mm(v):
    return np.asarray(v, float) / 1000.0


def tilt_of(R):
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


def flat(v):
    return unit(np.r_[np.asarray(v, float)[:2], 0.0])


def yaw_to(a, b):
    """Rotation about the vertical that turns the horizontal direction a into b."""
    a, b = flat(a), flat(b)
    return rot(UP, float(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)))


class Skill:
    def __init__(self, rig, spec, lib):
        self.rig, self.s, self.lib = rig, dict(spec), lib
        if self.s.get("mirror") and self.s.get("at") is not None:
            # A point beside a target is given for its -x side; it is taken on the side that faces the robot.
            if (rig.tR @ np.r_[np.asarray(self.s["at"], float)[:2], 0.0])[0] > 0:
                self.s["at"] = [-self.s["at"][0], *self.s["at"][1:]]
                if self.s.get("slide") is not None:
                    self.s["slide"] = [-self.s["slide"][0], self.s["slide"][1]]
        self.m = {}
        self.lo, self.hi = rig.shape.min(0), rig.shape.max(0)
        self.H = float(self.hi[2])
        self.tlo, self.thi = rig.bounds(rig.target_geoms)
        self.events = []
        self.side = float(np.sign(rig.p0[1] - rig.tp[1]) or 1.0)  # +1: the actor starts at +y of the target
        # Flames drawn on a burning target (plan option `fire`): they have no collision shape, so the heights that
        # are taken from the shape of the target would lead the hand through them. With `fire` they count as solid:
        # things are carried over them, poured from above them and let go above them.
        self.fire = rig.flames() if self.opt("fire") else None
        # A pan, a wok or a tray with a handle: its origin is the middle of its bounding box, handle included, so a lid
        # put "on the pan" sat 59 mm off its bowl. Where the asset has a floor slab, the middle of that slab is the
        # middle of the bowl: it is the default point of the target, and the point of such an actor that is set down.
        self.bowl = self._floor_centre("destination_1", rig.tR, rig.tp)
        self.base = self._floor_centre("imported_1", rig.R0, rig.p0)

    def _floor_centre(self, prefix, R, p):
        """Middle of the floor slab of an asset in its own frame (m), or None when it has none or it is at the origin."""
        rig = self.rig
        model = rig.sim.model
        for g in range(model.ngeom):
            name = model.geom_id2name(g)
            if name and name.startswith(prefix) and name.endswith("_floor"):
                lo, hi = rig.bounds({g}, collision_only=False)
                c = R.T @ ((lo + hi) / 2 - p)
                return c[:2] if float(np.linalg.norm(c[:2])) > 0.005 else None
        return None

    # ------------------------------------------------------------ geometry
    def opt(self, key, default=None):
        return self.s.get(key, default)

    def target_point(self, at=None, default_top=True):
        """World point on the target from an offset (mm) in the target frame. Without z: the surface under a ray."""
        rig = self.rig
        given = self.opt("at") if at is None else at
        at = [float(x) for x in ([0, 0] if given is None else given)]
        xy = rig.tp[:2] + (rig.tR @ np.r_[mm(at[:2]), 0.0])[:2]
        if given is None and self.bowl is not None:
            xy = rig.tp[:2] + (rig.tR @ np.r_[self.bowl, 0.0])[:2]
        if len(at) > 2:
            return np.r_[xy, rig.tp[2] + at[2] / 1000.0]
        h = rig.height_at(xy)
        if h is None and given is None:
            # The origin of the asset is not on it (a pair of glasses beside its origin): take the middle of its box.
            xy = (self.tlo[:2] + self.thi[:2]) / 2
            h = rig.height_at(xy)
        if h is None:
            h = self.thi[2] if default_top else TABLE_Z
        return np.r_[xy, h]

    def top_under(self, centre, radius, direction=None, length=0.0, floor=TABLE_Z, box=False):
        """Highest target surface under a disc, or under a strip that extends `length` from it along `direction`.

        box: wherever the strip crosses the bounding box of the target, count the full height of the target (thin walls
        and rims are easily missed by single rays).
        """
        rig = self.rig
        best = floor
        steps = max(1, int(np.ceil(length / 0.015)))
        d = np.zeros(3) if direction is None else flat(direction)
        ring = [np.zeros(2)] + [r * np.array([np.cos(a), np.sin(a)]) for r in (radius / 2, radius)
                                for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        for i in range(steps + 1):
            c = np.asarray(centre, float)[:2] + d[:2] * length * i / steps
            if self.fire is not None and (c > self.fire[0][:2] - radius).all() and (c < self.fire[1][:2] + radius).all():
                best = max(best, self.fire[1][2] + 0.01)
            if box and (c > self.tlo[:2] - radius).all() and (c < self.thi[:2] + radius).all():
                best = max(best, self.thi[2])
                continue
            for off in ring:
                h = rig.height_at(c + off)
                if h is not None:
                    best = max(best, h)
        return best + self.opt("flame", 0) / 1000.0

    def band(self, z0, z1):
        """Horizontal extents of the actor between two heights (object frame, metres)."""
        pts = self.rig.shape
        pts = pts[(pts[:, 2] >= z0) & (pts[:, 2] <= z1)]
        if len(pts) < 4:
            pts = self.rig.shape
        return pts[:, :2].min(0), pts[:, :2].max(0)

    def tool_point(self, name=None):
        """A point of the actor in its own frame: explicit mm, or the extreme along a signed axis such as '+y'."""
        name = self.opt("q", "bottom") if name is None else name
        if not isinstance(name, str):
            return mm(name)
        pts = self.rig.shape
        if name == "bottom":
            if self.base is not None:
                return np.array([self.base[0], self.base[1], self.lo[2]])
            return np.array([(self.lo[0] + self.hi[0]) / 2, (self.lo[1] + self.hi[1]) / 2, self.lo[2]])
        if name == "top":
            top = pts[pts[:, 2] > self.hi[2] - 0.004]
            return np.r_[top[:, :2].mean(0), self.hi[2]]
        part = name.split(":")
        spec = part[1] if part[0] in ("head", "under") else part[0]
        axis = np.zeros(3)
        axis["xyz".index(spec[1])] = 1.0 if spec[0] == "+" else -1.0
        proj = pts @ axis
        if part[0] in ("head", "under"):
            # The end piece of a tool (so many mm from its extreme): its centre, at its lowest height.
            end = pts[proj > proj.max() - float(part[2]) / 1000.0]
            c = (end.min(0) + end.max(0)) / 2
            return np.r_[c[:2], end[:, 2].min() if part[0] == "head" else c[2]]
        end = pts[proj > proj.max() - 0.004]
        return end.mean(0)

    # -------------------------------------------------------------- grasps
    def lib_grasp(self, turn=None):
        """A top-down grasp verified in release v7 for this asset: (R, p) of the grip site in the object frame.

        turn: rotation about the vertical the object will get at work; the hand orientation is chosen for both poses.
        """
        a = self.rig.scene["actor_asset"]
        recs = [r for r in self.lib.get(a, []) if r["R"][2][2] < -0.85]
        if not recs:
            raise Fail(f"no stored grasp for {a}")
        hold = self.opt("hold")
        axis = np.zeros(3)
        if hold == "handle":
            ax = self.opt("axis", "+y")
            axis["xyz".index(ax[1])] = 1.0 if ax[0] == "+" else -1.0
            r = min(recs, key=lambda r: float(np.dot(r["p"], axis)))
        elif hold == "tip":
            ax = self.opt("axis", "+y")
            axis["xyz".index(ax[1])] = 1.0 if ax[0] == "+" else -1.0
            r = max(recs, key=lambda r: float(np.dot(r["p"], axis)))
        else:
            r = min(recs, key=lambda r: float(np.linalg.norm(np.asarray(r["p"])[:2])))
        R, p = np.array(r["R"], float), np.array(r["p"], float)
        # Re-orthonormalise the stored matrix around its approach axis.
        R = hand_frame(R[:, 2], R[:, 0])
        if self.opt("shift") is not None:
            p = p + mm(self.opt("shift"))
        if self.opt("site_z") is not None:
            p[2] = self.opt("site_z") / 1000.0  # height of the grip site above the bottom of the object
        spin = self.opt("spin", 0)
        if spin:
            Rz = rot(UP, np.radians(spin))
            R, p = Rz @ R, Rz @ p
        if self.opt("deep", False) and R[2, 2] < -0.95:
            # Take a lying tool with the pads around the middle of its section, as low as the table allows.
            rig = self.rig
            lo, hi = rig.span_at((rig.p0 + rig.R0 @ p)[:2])
            if lo is not None and hi is not None:
                want = (lo + hi) / 2 - 0.004 - rig.p0[2]
                floor = TABLE_Z + TIP + 0.003 - rig.p0[2]
                p[2] = min(p[2], max(floor, want))
        flip = self.opt("flip")
        if flip is None:
            # Of the two equivalent hand orientations take the one that leaves the last joint more room.
            Rw = self.rig.R0 @ R
            poses = [np.eye(3)] + ([] if turn is None else [turn])
            margin = lambda Rh: min(self.rig.wrist_margin(T @ Rh) for T in poses)
            flip = margin(Rw @ FLIP) > margin(Rw) + 0.2
        if flip:
            R = R @ FLIP
        return R, p

    def custom_grasp(self):
        """Grasp given in the plan: grip-site position (mm), approach and closing axes, all in the object frame."""
        g = self.opt("G")
        R = hand_frame(g.get("approach", [0, 0, -1]), g.get("closing", [1, 0, 0]))
        if self.opt("flip"):
            R = R @ FLIP
        return R, mm(g["p"])

    def side_grasp(self, toward):
        """Grasp of a standing vessel at its body from the side away from `toward`, the hand tilted down by beta.

        The vessel is later tilted about the finger axis. Two finger contacts alone leave that rotation free, so the
        hand goes in until its palm meets the vessel (`feel`), which gives the third support.
        Returns (G, pour direction in the object frame).
        """
        rig = self.rig
        want = rig.R0.T @ flat(toward)
        pts = rig.shape
        centre = np.array([(self.lo[0] + self.hi[0]) / 2, (self.lo[1] + self.hi[1]) / 2])
        mid = self.band(0.35 * self.H, 0.65 * self.H)
        wx, wy = mid[1] - mid[0]
        if abs(wx - wy) <= 0.008 and max(wx, wy) <= 0.076:
            Do = want.copy()
        else:
            if min(wx, wy) > 0.078:
                raise Fail("body too wide for a side grasp")
            close_axis = 0 if wx < wy else 1
            if max(wx, wy) <= 0.076 and abs(want[1 - close_axis]) < abs(want[close_axis]):
                close_axis = 1 - close_axis  # both widths fit: pour along the axis that points at the target
            Do = np.zeros(3)
            Do[1 - close_axis] = 1.0 if want[1 - close_axis] >= 0 else -1.0
            # A spout that is off the middle of the body decides the side that is poured from.
            spout = float((pts[pts[:, 2] > self.H - 0.005][:, :2].mean(0) - centre) @ Do[:2])
            if abs(spout) > 0.008:
                Do = Do * np.sign(spout)
        # Profile of the back of the vessel: how far it reaches against the pour direction at each height.
        rel = (pts[:, :2] - centre) @ -Do[:2]
        zs = np.arange(0.0, self.H + 1e-9, 0.004)
        rho = np.array([rel[(pts[:, 2] >= z - 0.004) & (pts[:, 2] <= z + 0.004)].max(initial=0.0) for z in zs])
        beta = np.radians(self.opt("beta", 45.0))
        h = self.opt("grip_height")
        if h is None:
            # Stay on the body: below the height where the width across the fingers falls off (a neck).
            across = np.abs((pts[:, :2] - centre) @ np.array([-Do[1], Do[0]]))
            width = np.array([across[(pts[:, 2] >= z - 0.004) & (pts[:, 2] <= z + 0.004)].max(initial=0.0) for z in zs])
            wide = zs[(width >= 0.85 * width[zs >= 0.2 * self.H].max()) & (zs >= 0.2 * self.H)]
            body_top = float(wide.max()) if len(wide) else self.H
            h = float(np.clip(body_top - 0.014, 0.045, self.H - 0.010))
            for cand in np.arange(min(self.H - 0.010, body_top - 0.010), 0.040, -0.004):
                b = max(0.0, float(np.interp(cand, zs, rho)) - PALM)
                above = zs[(zs > cand) & (zs <= cand + 0.045)]
                # The palm face leans back by beta: what is above the fingers must stay in front of it.
                if all(np.interp(z, zs, rho) <= b + PALM / np.cos(beta) - (z - cand) * np.tan(beta) + 0.012 for z in above):
                    h = float(cand)
                    break
            h -= self.opt("lower", 0) / 1000.0
        else:
            h = h / 1000.0
        Dw = flat(rig.R0 @ Do)
        a = Dw * np.cos(beta) - UP * np.sin(beta)
        c = np.cross(UP, Dw) * self.opt("sign", -1.0)
        Rg = hand_frame(a, c)
        pg = rig.p0 + rig.R0 @ np.r_[centre, h] + a * self.opt("deeper", 0.003)
        self.m.update(grip_height_mm=round(1000 * h), grip_beta=round(np.degrees(beta)))
        return (rig.R0.T @ Rg, rig.R0.T @ (pg - rig.p0)), Do

    def take(self, G, lift=0.03, back=0.07, feel=False):
        rig = self.rig
        moved, turned = rig.grasp(G, back=back, clear=self.opt("clear", 0.04), feel=feel)
        self.m.update(grasp_shift_mm=round(1000 * moved, 1), grasp_turn_deg=round(turned, 1), t_grasp=rig.t,
                      finger_mm=round(1000 * rig.finger, 1))
        if moved > self.opt("max_shift", 0.02) or turned > self.opt("max_turn", 12.0):
            raise Fail(f"object disturbed by the grasp ({1000 * moved:.0f} mm, {turned:.0f} deg)")
        if lift:
            rig.lift(lift)

    # ------------------------------------------------------------- carrying
    def carry(self, q, goal, Ro=None, clear=None, speed=0.008, extra=()):
        """Lift the held object, travel above everything on the way and stop above `goal` (point q at goal)."""
        rig = self.rig
        Ro = rig.oR if Ro is None else Ro
        start = rig.point(q)
        goal = np.asarray(goal, float)
        low = rig.lowest(Ro, q)
        radius = float(np.linalg.norm((self.hi - self.lo)[:2]) / 2)
        if clear is None:
            d = goal - start
            top = self.top_under(start, radius, direction=d, length=float(np.linalg.norm(d[:2])), box=True)
            for g in (rig.rest_geoms,):
                if g:
                    top = max(top, rig.bounds(g)[1][2])
            clear = top + self.opt("margin", 0.03)
        z = max(clear - low, goal[2], start[2])
        z = min(z, start[2] + 0.55)
        way = [(np.r_[start[:2], z], None), (np.r_[goal[:2], z], Ro)]
        way += list(extra)
        if not rig.follow(q, way, speed=speed, settle=10, tol=0.006):
            raise Fail("carry did not reach its way-point: " + rig.pose_error(*rig.gripper_target(q, way[-1][0], way[-1][1] if way[-1][1] is not None else Ro))
                       + f", height {z - TABLE_Z:.2f}")
        return z

    def lower(self, q, goal, Ro, speed=0.004, stop=None, floor=None):
        """Lower the held object until `stop` fires or point q is at `goal`. Returns whether `stop` fired."""
        rig = self.rig
        return bool(rig.follow(q, [(goal, Ro)], speed=speed, until=stop, settle=8, tol=0.003))

    def finish(self, retreat=0.08, home=True, direction=None):
        rig = self.rig
        rig.release(retreat=retreat, direction=direction)
        if home:
            rig.home(z=max(rig.e0[2], rig.ep[2]) if self.opt("high_home") else None)
        rest = rig.at_rest() or self.settled()
        self.m.update(rest=bool(rest), released=not rig.grasped())

    def settled(self, steps=40):
        """True when the object is where it was two seconds earlier (a round thing on a hard plate keeps trembling
        by a few millimetres per second without going anywhere)."""
        rig = self.rig
        p, R = rig.op, rig.oR
        rig.hold(steps)
        return bool(np.linalg.norm(rig.op - p) < 0.0015 and np.degrees(angle_between(rig.oR, R)) < 1.5)

    def retreat(self, height=0.08, steps=6):
        """End of a tool skill: take the tool away from the target and hold it."""
        rig = self.rig
        p = rig.ep + UP * height
        rig.follow(None, [(p, None)], speed=0.007, need_grasp=False, settle=4)
        rig.hold(steps)
        self.m.update(held_at_end=bool(rig.grasped()))

    # ------------------------------------------------------------ recording
    def final_state(self, goal=None):
        rig = self.rig
        p, R = rig.op, rig.oR
        tl = rig.tR.T @ (p - rig.tp)
        lo, hi = rig.bounds(rig.actor_geoms)
        inside = bool((lo[:2] > self.tlo[:2] - 0.005).all() and (hi[:2] < self.thi[:2] + 0.005).all())
        centre_in = bool(((lo[:2] + hi[:2]) / 2 > self.tlo[:2]).all() and ((lo[:2] + hi[:2]) / 2 < self.thi[:2]).all())
        self.m.update(
            final_xyz_target_mm=np.round(1000 * tl).astype(int).tolist(),
            final_tilt_deg=round(angle_between(R, rig.R0) * 180 / np.pi, 1),
            final_lean_deg=round(tilt_of(R @ rig.R0.T), 1),  # of the axis that stood upright at the start
            final_bottom_mm=round(1000 * (lo[2] - TABLE_Z), 1),
            final_top_mm=round(1000 * (hi[2] - TABLE_Z), 1),
            touching_target=bool(rig.touching(rig.actor_geoms, rig.target_geoms)),
            gap_mm=round(1000 * rig.gap(rig.actor_geoms, rig.target_geoms), 1),  # distance to the target, at most 50
            footprint_inside=inside,
            centre_inside=centre_in,
            steps=rig.t,
        )
        self.m["target_top_mm"] = round(1000 * (self.thi[2] - TABLE_Z), 1)
        if goal is not None:
            self.m["offset_mm"] = round(1000 * float(np.linalg.norm((rig.point(self.tool_point("bottom")) - goal)[:2])), 1)
            self.m["goal_height_mm"] = round(1000 * (goal[2] - TABLE_Z), 1)


# ======================================================================== transfer
def transfer(rig, spec, lib):
    """Pick the actor up and put it on, in or next to the target.

    release: 'set' lowers until contact and opens the hand, 'drop' opens it at a height, 'slide' sets the object on the
    table and pushes it along `slide` until it touches the target.
    """
    k = Skill(rig, spec, lib)
    goal = k.target_point()
    if k.opt("grasp") == "side":
        # Something that cannot be taken from above (a burning candle): at its body, from the side, like a vessel.
        G, _ = k.side_grasp(goal - rig.p0)
        k.take(G, lift=0.02, back=0.09, feel=True)
    else:
        G = k.custom_grasp() if k.opt("G") else k.lib_grasp()
        k.take(G)
    q = k.tool_point(k.opt("q", "bottom"))
    Ro = rig.oR
    lean_dir = None
    if k.opt("slant"):
        # Round 9: a straw, a spoon or a ladle goes into a cup the way a hand puts it there. Its lower end comes down
        # on the floor of the vessel, `back` mm from the middle and away from the wall it then leans on; it is held
        # leaning by `deg` from the vertical and let go just above the floor. side: 'in' leans toward the middle of
        # the table, 'out' away from it (both along the image, so that the slant is seen from the front).
        sl = k.opt("slant")
        inward = -1.0 if rig.tp[1] > 0 else 1.0
        lean_dir = np.array([0.0, inward if sl.get("side", "in") == "in" else -inward, 0.0])
        goal = goal - lean_dir * sl.get("back", 20) / 1000.0
        k.s.update(point_down=sl.get("end", "+y"), lean_deg=sl.get("deg", 50.0), release="drop", height=sl.get("height", 8))
    elif k.opt("lean_to") is not None:
        lean_dir = flat(rig.tR @ np.r_[np.asarray(k.opt("lean_to"), float), 0.0])
    if k.opt("point_down"):
        # A lying tool is turned upright with the named end down (a syringe: needle first) and let go like that. Its
        # turn about the vertical is free, so the hand, which then lies level, points where the arm has most room.
        ax = k.opt("point_down")
        axis = np.zeros(3)
        axis["xyz".index(ax[1])] = 1.0 if ax[0] == "+" else -1.0
        a = flat(rig.oR @ axis)
        R1 = rot(np.cross(a, -UP), np.pi / 2) @ rig.oR
        ahead = R1 @ rig.oR.T @ rig.eR[:, 2]
        heading = k.opt("heading")
        if heading is None:
            # Of the four ways the level hand can point, the one that leaves the last joint most room.
            grip = rig.oR.T @ rig.eR
            heading = max(([1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [-1.0, 0.0]),
                          key=lambda h_: rig.wrist_margin(yaw_to(ahead, np.r_[h_, 0.0]) @ R1 @ grip))
        Ro = yaw_to(ahead, np.r_[np.asarray(heading, float), 0.0]) @ R1
        if lean_dir is not None:
            # Not quite upright: the upper end leans toward a direction (`lean_to`: in the frame of the target, mm
            # are not meant), so that the tool falls that way after its point has landed.
            Ro = rot(np.cross(UP, lean_dir), np.radians(k.opt("lean_deg", 12.0))) @ Ro
        q = k.tool_point(ax)
    if k.opt("turn"):
        Ro = rot(UP, np.radians(k.opt("turn"))) @ Ro
    if k.opt("yaw") is not None:  # world yaw of the object's x axis at the goal
        Ro = rot(UP, np.radians(k.opt("yaw")) - np.arctan2(rig.oR[1, 0], rig.oR[0, 0])) @ rig.oR
    if k.opt("on_table"):
        goal[2] = TABLE_Z
    mode = k.opt("release", "set")
    height = k.opt("height", 100) / 1000.0
    if k.fire is not None:
        # Into a fire nothing is set down by hand: it is let go just above the flames.
        mode, height = "drop", k.opt("fire_height", 30) / 1000.0
    low = rig.lowest(Ro, q)
    radius = float(np.linalg.norm((k.hi - k.lo)[:2]) / 2)
    if mode == "drop":
        top = k.top_under(goal, min(radius, 0.05)) if not k.opt("slant") else goal[2]
        z_release = max(top, goal[2]) + height - low
        if k.fire is None and height >= 0.08:
            # Into a bucket or a bin the object is let go above the rim, not by a hand that reaches inside.
            z_release = max(z_release, k.thi[2] + k.opt("rim_clear", 40) / 1000.0 - low)
        z = k.carry(q, np.r_[goal[:2], z_release], Ro)
        if z > z_release + 0.004:
            rig.follow(q, [(np.r_[goal[:2], z_release], Ro)], speed=0.006, settle=8)
        rig.hold(k.opt("pause", 6))
        k.m["release_height_mm"] = round(1000 * (rig.point(q)[2] + low - max(top, goal[2])), 1)
        k.m["t_release"] = rig.t
        rig.set_gripper(False, 10)
        rig.at_rest(steps=50)
        rig.home()
        rig.at_rest(steps=20)
        k.m.update(rest=bool(rig.speed()[0] < 0.01), released=not rig.grasped())
    elif mode == "plug":
        # A plug goes into a socket in the side of the target: the object is set on the table in front of the socket
        # with its plug end (`plug`, a signed axis) toward it and pushed in along `slide` by `depth` mm. `goal` is
        # the mouth of the socket.
        d = flat(rig.tR @ np.r_[np.asarray(k.opt("slide"), float), 0.0])
        ax = k.opt("plug", "+y")
        axis = np.zeros(3)
        axis["xyz".index(ax[1])] = 1.0 if ax[0] == "+" else -1.0
        Ro = yaw_to(rig.oR @ axis, d) @ rig.oR
        q = k.tool_point(ax)
        z = TABLE_Z + 0.003 - rig.lowest(Ro, q)
        mouth = np.r_[goal[:2], z]
        start = mouth - d * 0.03
        k.carry(q, start + UP * 0.03, Ro)
        if not rig.follow(q, [(start, Ro)], speed=0.005, settle=8):
            raise Fail("pose in front of the socket not reached: " + rig.pose_error(*rig.gripper_target(q, start, Ro)))
        k.m["t_before"] = rig.t
        depth = k.opt("depth", 14) / 1000.0
        rig.follow(q, [(mouth + d * depth, Ro)], speed=0.002, settle=6, need_grasp=False,
                   until=lambda: rig.touching(rig.robot_geoms, rig.target_geoms))
        k.m["t_release"] = rig.t
        rig.release(retreat=0.07)
        rig.home()
        k.m.update(rest=bool(rig.at_rest() or k.settled()), released=not rig.grasped(),
                   plug_depth_mm=round(1000 * float((rig.point(q) - mouth) @ d), 1),
                   plug_side_mm=round(1000 * float((rig.point(q) - mouth) @ np.cross(UP, d)), 1))
    elif mode == "slide":
        d = flat(rig.tR @ np.r_[np.asarray(k.opt("slide"), float), 0.0])
        gap = k.opt("gap", 0.02 + radius)  # the object starts clear of the target, whatever its size
        start = goal - d * gap
        start[2] = TABLE_Z + 0.004 - low
        k.carry(q, start + UP * 0.03, Ro)
        rig.follow(q, [(start, Ro)], speed=0.005, settle=8)
        touched = rig.follow(q, [(start + d * (gap + 0.03), Ro)], speed=0.003,
                             until=lambda: rig.touching(rig.actor_geoms, rig.target_geoms))
        k.m["slid_to_contact"] = bool(touched)
        k.m["t_release"] = rig.t
        rig.release(retreat=0.06, direction=k.opt("leave"))
        if not touched and rig.gap(rig.actor_geoms, rig.target_geoms) > 0.002:
            # The hand met the target before a small flat object did: the closed fingertips push it the rest of the way.
            R_ = rig.eR
            lo_, hi_ = rig.bounds(rig.actor_geoms)
            c = (lo_ + hi_) / 2
            back = float(np.abs((hi_ - lo_)[:2] / 2) @ np.abs(d[:2]))
            z_tip = max(TABLE_Z + 0.004, lo_[2] + 0.002) - float((R_[:, 2] * TIP)[2])
            behind = np.r_[(c - d * (back + 0.022))[:2], z_tip]
            rig.set_gripper(True, 8)
            rig.follow(None, [(np.r_[behind[:2], rig.ep[2]], R_), (behind, R_)], speed=0.006, settle=6)
            pushed = rig.follow(None, [(behind + d * 0.06, R_)], speed=0.002, settle=0,
                                until=lambda: rig.touching(rig.actor_geoms, rig.target_geoms) or rig.touching(rig.robot_geoms, rig.target_geoms))
            k.m["pushed_to_contact"] = bool(pushed and rig.touching(rig.actor_geoms, rig.target_geoms))
            rig.follow(None, [(rig.ep - d * 0.02, R_), (rig.ep - d * 0.02 + UP * 0.08, R_)], speed=0.006, settle=4)
            rig.gcmd = -1.0
        rig.home()
        k.m.update(rest=bool(rig.at_rest() or k.settled()), released=not rig.grasped())
    else:
        k.carry(q, goal + UP * (0.02 - low), Ro)
        target = goal + UP * (k.opt("gap_mm", 3) / 1000.0 - low)

        def stop():
            return rig.touching(rig.actor_geoms, rig.target_geoms) or rig.touching(rig.robot_geoms, rig.target_geoms)

        hit = k.lower(q, target, Ro, speed=k.opt("lower_speed", 0.004), stop=stop if not k.opt("blind") else None)
        k.m["lowered_to_contact"] = bool(hit)
        if hit and rig.touching(rig.robot_geoms, rig.target_geoms):
            rig.follow(q, [(rig.point(q) + UP * 0.004, Ro)], speed=0.003, settle=3, need_grasp=False)
        if k.opt("press"):
            rig.keep(q, rig.point(q), Ro, k.opt("press"), push=[0, 0, -0.004])
        k.m["t_release"] = rig.t
        k.finish(direction=k.opt("leave"))
    k.final_state(goal)
    return k.m


# ============================================================================ pour
def pour(rig, spec, lib):
    k = Skill(rig, spec, lib)
    goal = k.target_point()
    style = k.opt("grasp", "side")
    if style == "side":
        G, Do = k.side_grasp(goal - rig.p0)
        k.take(G, lift=0.02, back=0.09, feel=True)
        axis_xy = np.array([(k.lo[0] + k.hi[0]) / 2, (k.lo[1] + k.hi[1]) / 2])
        site = rig.oR.T @ (rig.ep - rig.op)
        k.m["grip_behind_axis_mm"] = round(1000 * float((axis_xy - site[:2]) @ Do[:2]), 1)
    else:
        G = k.custom_grasp() if k.opt("G") else k.lib_grasp()
        k.take(G, lift=0.02)
        Do = unit(np.r_[np.asarray(k.opt("pour_dir"), float), 0.0]) if k.opt("pour_dir") is not None else None
        if Do is None:
            off = np.r_[G[1][:2], 0.0]
            if np.linalg.norm(off) > 0.02:
                Do = -unit(off)
            else:
                Do = unit(np.cross(UP, G[0][:, 0]))
                if (rig.oR @ Do) @ flat(goal - rig.op) < 0:
                    Do = -Do
    # Lip: the rim point of the opening in the pour direction.
    # A tube stands on its cap: the nozzle is its lower end. It is held over the point with the nozzle down and leaned
    # back, away from the target, so that the nozzle points at it.
    nozzle = k.opt("nozzle") == "bottom"
    if k.opt("lip") is not None:
        q = mm(k.opt("lip"))
    elif nozzle:
        q = np.array([(k.lo[0] + k.hi[0]) / 2, (k.lo[1] + k.hi[1]) / 2, k.lo[2]])
    else:
        top = rig.shape[rig.shape[:, 2] > k.H - 0.005]
        c = top[:, :2].mean(0)
        r = float(((top[:, :2] - c) @ Do[:2]).max())
        q = np.r_[c + Do[:2] * r, k.H]
    theta = np.radians(k.opt("tilt", 90.0))
    D = flat(goal - rig.point(q)) if k.opt("travel_dir", True) else flat(rig.oR @ Do)
    if k.opt("pour_world") is not None:
        # A vessel that is held from above ends with the hand beyond its lip. Tipped toward the robot, the hand and
        # the forearm stay on the robot's side of the target instead of reaching over it.
        # "outward": away from the robot and from the side the vessel came from; "inward": away from the robot and
        # back toward that side; "ahead": straight away from the robot.
        side = 1.0 if goal[1] >= rig.p0[1] else -1.0
        named = {"outward": [1.0, side], "inward": [1.0, -side], "ahead": [1.0, 0.0]}
        pw = k.opt("pour_world")
        D = flat(np.r_[np.asarray(named[pw] if isinstance(pw, str) else pw, float), 0.0])
    R_up = yaw_to(rig.oR @ Do, D) @ rig.oR
    n = np.cross(UP, D)
    # Body radius around the vessel axis and the clearance it needs when it lies over the target.
    r_body = float(np.max(np.abs(rig.shape[:, :2] - np.array([(k.lo[0] + k.hi[0]) / 2, (k.lo[1] + k.hi[1]) / 2])) @ np.abs(Do[:2])))
    r_side = float(np.linalg.norm((k.hi - k.lo)[:2]) / 2)
    L = k.opt("standoff", 0) / 1000.0
    # The whole height of the target counts wherever the vessel is over it: rays miss thin walls and rims.
    top = k.top_under(goal - D * L, r_side + 0.01, direction=D, length=L + 0.02, box=True)
    top = max(top, goal[2])
    if k.opt("top") is not None:
        top = TABLE_Z + k.opt("top") / 1000.0
    # What the lip needs under it. While the vessel is tipped about its lip, everything behind the lip rises; only
    # what reaches ahead of the lip (a body that is wider than its neck) comes down below it. `high` keeps the old,
    # larger allowance of the whole body radius (with a long handle that was 150 mm and more).
    ahead = max(0.0, float(((rig.shape[:, :2] - q[:2]) @ Do[:2]).max())) if Do is not None else r_body
    reach = r_body if k.opt("high") else min(r_body, ahead + 0.012)
    c = max(k.opt("above", 20) / 1000.0, 0.012 + reach) if theta > np.radians(75) else k.opt("above", 30) / 1000.0
    q_low = q - np.array([0, 0, k.H])  # point of the axis line at the bottom, below the lip

    def lip_at(s):
        phi = theta * s
        z = top + max(c, 0.015 + reach + k.H * np.cos(phi))
        if nozzle:
            z = top + k.opt("above", 20) / 1000.0 + r_body * abs(np.sin(phi))
        return np.r_[goal[:2] - D[:2] * L * (1 - s), z], rot(n, phi) @ R_up

    p_pre, _ = lip_at(0.0)
    k.carry(q, p_pre, R_up, clear=top + 0.02)
    if not rig.follow(q, [(p_pre, R_up)], speed=0.006, settle=12):
        raise Fail("pre-pour pose not reached")
    k.m["t_pre"] = rig.t
    steps = max(20, int(abs(theta) / k.opt("tilt_speed", 0.032)))
    track = {"tilt": 0.0, "over": 0, "touch": 0, "lip_err": []}

    def watch():
        t = tilt_of(rig.oR)
        track["tilt"] = max(track["tilt"], t)
        lip = rig.point(q)
        e = float(np.linalg.norm((lip - goal)[:2]))
        if t >= k.opt("watch_tilt", 50):
            track["lip_err"].append(e)
            if e <= k.opt("tolerance", 30) / 1000.0 and lip[2] > goal[2]:
                track["over"] += 1
        if rig.touching(rig.actor_geoms, rig.target_geoms) or rig.touching(rig.robot_geoms, rig.target_geoms):
            track["touch"] += 1

    def sweep(a, b):
        poses = []
        for i in range(1, steps + 1):
            u = i / steps
            u = u * u * (3 - 2 * u)
            poses.append(lip_at(a + (b - a) * u))
        prev = None
        from scipy.spatial.transform import Rotation

        for pc, Rc in poses:
            ge, gR = rig.gripper_target(q, pc, Rc)
            ffp = None if prev is None else ge - prev[0]
            ffr = None if prev is None else Rotation.from_matrix(gR @ prev[1].T).as_rotvec()
            rig.servo(ge, gR, 1.0, 1.0, ffp=ffp, ffr=ffr)
            prev = (ge, gR)
            if not rig.held():
                raise Fail("vessel lost while tilting")
            watch()

    sweep(0.0, 1.0)
    p_end, R_end = lip_at(1.0)
    rig.keep(q, p_end, R_end, k.opt("hold", 28), each=watch)
    k.m["t_poured"] = rig.t
    # Round 9: the demonstration ends with the vessel tipped over the target. Bringing it back upright and putting it
    # back was only a tidy ending; it is kept as an option (`put_back`) and no task uses it.
    if k.opt("put_back", False):
        sweep(1.0, 0.0)
    k.m.update(
        tilt_max_deg=round(track["tilt"], 1),
        ticks_over_target=track["over"],
        lip_error_mm=round(1000 * float(np.median(track["lip_err"])), 1) if track["lip_err"] else None,
        contact_ticks=track["touch"],
        lip_height_mm=round(1000 * (p_end[2] - goal[2]), 1),
    )
    # Put the vessel back where it stood.
    if k.opt("put_back", False):
        home = rig.p0 + np.array([0, 0, 0.004])
        o = np.zeros(3)
        back = yaw_to(rig.oR @ Do, rig.R0 @ Do) @ rig.oR if not k.opt("keep_yaw") else rig.oR
        z = max(rig.op[2], top + 0.02 - rig.lowest(back, o))
        way = [(np.r_[home[:2], z], back), (home + UP * 0.02, back)]
        # A vessel that was turned by more than a quarter circle on the way out is turned back the same way round:
        # the shorter of two nearly equal turns could be the other one, which ends in the joint limits.
        a, b = flat(rig.R0 @ Do), flat(R_up @ Do)
        out = float(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))
        if abs(out) > np.pi / 2:
            from scipy.spatial.transform import Rotation

            turn = float(Rotation.from_matrix(R_up @ rig.R0.T).as_rotvec()[2])
            out = abs(out) * (1.0 if turn >= 0 else -1.0)
            mid = (np.r_[(rig.op[:2] + home[:2]) / 2, z], rot(UP, out / 2) @ back)
            way.insert(0, mid)
        rig.follow(o, way, speed=0.009, settle=6, tol=0.006)
        table = rig.fixed_geoms - rig.target_geoms
        rig.follow(o, [(home - UP * 0.004, back)], speed=0.004, settle=0, need_grasp=False,
                   until=lambda: rig.touching(rig.actor_geoms, table))
        k.finish(retreat=0.07, direction=-rig.eR[:, 2])
        k.m["upright_at_end"] = bool(tilt_of(rig.oR) < 12)
        k.m["back_offset_mm"] = round(1000 * float(np.linalg.norm((rig.op - rig.p0)[:2])), 1)
    else:
        rig.keep(q, p_end, R_end, 6, each=watch)
        k.m["held_at_end"] = bool(rig.grasped())
        k.m["tilt_at_end_deg"] = round(tilt_of(rig.oR), 1)
    k.final_state()
    return k.m


# ============================================================================ wipe
def wipe(rig, spec, lib):
    """Rub a pad, cloth or brush over a surface of the target: `cycles` back-and-forth strokes in contact."""
    k = Skill(rig, spec, lib)
    goal = k.target_point()
    normal = unit(k.opt("normal", [0, 0, 1]))  # surface normal (world), pointing away from the surface
    t_obj = unit(k.opt("tool_axis", [0, 1, 0]))
    d = k.opt("stroke")
    if d is None and k.opt("align"):
        d = flat(rig.R0 @ t_obj)  # a blade cuts along itself, as it lies
    elif d is None:
        ext = (rig.tR.T @ np.diag(k.thi - k.tlo) @ rig.tR).diagonal()
        d = rig.tR @ (np.array([1.0, 0, 0]) if abs(ext[0]) > abs(ext[1]) else np.array([0, 1.0, 0]))
    else:
        d = rig.tR @ np.r_[np.asarray(d, float), 0.0] if len(d) == 2 else np.asarray(d, float)
    d = unit(d - normal * (d @ normal))
    turn = None
    if k.opt("align"):
        # The tool axis goes along the stroke; of the two ways the one that turns the tool less, unless `point` says
        # where the working end has to point ('away' from the robot, 'toward' it, or 'out' to the side of the target).
        want = k.opt("point")
        if want == "away":
            d = d if d[0] >= 0 else -d
        elif want == "toward":
            d = d if d[0] <= 0 else -d
        elif want == "out":
            d = d if d[1] * (rig.tp[1] or -k.side) >= 0 else -d
        elif (rig.R0 @ t_obj) @ d < 0:
            d = -d
        turn = yaw_to(rig.R0 @ t_obj, d)
    G = k.custom_grasp() if k.opt("G") else k.lib_grasp(turn=turn)
    k.take(G)
    q = k.tool_point(k.opt("q", "bottom"))
    Ro = rig.oR
    if k.opt("turn"):
        Ro = rot(UP, np.radians(k.opt("turn"))) @ Ro
    if k.opt("align"):
        # The tool lies along the stroke and its working end dips toward the surface (about the axis that is square
        # to the stroke and to the surface normal: for a table top the usual pitch, for a standing panel a yaw).
        Ro = rot(np.cross(normal, d), np.radians(k.opt("pitch", 0.0))) @ yaw_to(rig.oR @ t_obj, d) @ rig.oR
    if k.opt("lean"):
        # A thin pad held between the fingertips: on a wide or rounded surface the fingertips would arrive first.
        # The hand leans about its closing axis, and the pad works with the edge that then is its lowest point.
        c = unit(rig.eR[:, 0])
        Ro = rot(c, np.radians(k.opt("lean"))) @ Ro
        side = np.cross(UP, rig.oR.T @ c)
        half = float(np.abs(rig.shape @ side).max())
        ends = [q + side * half * sgn for sgn in (1, -1)]
        q = min(ends, key=lambda e: float((Ro @ e)[2]))
    A = k.opt("amplitude", 35) / 1000.0
    cycles = k.opt("cycles", 2)
    above = goal + normal * 0.03
    if abs(normal[2]) > 0.9:
        k.carry(q, above - UP * rig.lowest(Ro, q) * 0 , Ro)
    else:
        k.carry(q, above, Ro, clear=max(k.thi[2], above[2] + rig.lowest(Ro, q)) + 0.02)
        rig.follow(q, [(above, Ro)], speed=0.006, settle=10)
    if k.opt("light"):
        touched = rig.follow(q, [(goal - normal * k.opt("reach_mm", 6) / 1000.0, Ro)], speed=0.003,
                             until=lambda: rig.gap(rig.actor_geoms, rig.target_geoms) < 0.003)
    else:
        touched = rig.follow(q, [(goal - normal * k.opt("reach_mm", 6) / 1000.0, Ro)], speed=0.004,
                             until=lambda: rig.touching(rig.actor_geoms, rig.target_geoms))
    if not touched:
        raise Fail("pad did not reach the surface")
    base = rig.point(q) - normal * k.opt("press_mm", 3) / 1000.0
    k.m["t_contact"] = rig.t
    track = {"contact": 0, "ticks": 0, "path": 0.0, "last": rig.point(q), "reversals": 0, "sign": 0, "span": [0.0, 0.0]}

    def watch():
        track["ticks"] += 1
        p = rig.point(q)
        step = float((p - track["last"]) @ d)
        track["last"] = p
        touch = rig.touching(rig.actor_geoms, rig.target_geoms)
        track["touch"] = track.get("touch", 0) + int(touch)
        # A thin blade held by its handle chatters on a stiff surface: between two control ticks it touches and
        # leaves again. For a blade the stroke therefore counts while it touches or is within 0.5 mm of the target.
        if touch or (k.opt("light") and rig.gap(rig.actor_geoms, rig.target_geoms) <= 0.0005):
            track["contact"] += 1
            track["path"] += abs(step)
        sgn = 0 if abs(step) < 0.0008 else int(np.sign(step))
        if sgn and track["sign"] and sgn != track["sign"]:
            track["reversals"] += 1
        if sgn:
            track["sign"] = sgn
        along = float((p - base) @ d)
        track["span"] = [min(track["span"][0], along), max(track["span"][1], along)]

    speed = k.opt("stroke_speed", 0.005)
    legs = ([A, -A] * cycles) + [0.0]
    # Strokes along the surface. The height follows the surface: lower while the pad is off it, ease while it presses.
    depth, pos, last = 0.0, 0.0, None
    light = k.opt("light")  # (lead of the hand reference on the surface, off it) in mm, or None for a pressed pad
    hand_p, hand_R, height = rig.ep.copy(), rig.eR.copy(), 0.0
    for a in legs:
        n_leg = max(2, int(np.ceil(abs(a - pos) / speed)))
        for j in range(1, n_leg + 1):
            u = j / n_leg
            u = u * u * (3 - 2 * u)
            along = pos + (a - pos) * u
            touching = rig.touching(rig.actor_geoms | rig.robot_geoms, rig.target_geoms)
            depth = min(0.03, depth + 0.0015) if not touching else max(-0.004, depth - 0.0004)
            ref = base + d * along - normal * depth
            ge, gR = rig.gripper_target(q, ref, Ro)
            if light:
                # A blade touches far from the fingers and turns in the hand when it is pressed hard, so it is not
                # steered by its own pose. The hand keeps its orientation and is asked to be a fixed few millimetres
                # below where it is: through the impedance controller that is a constant light push (about 0.5 N per
                # millimetre), whatever the height of the surface under the blade.
                gap = rig.gap(rig.actor_geoms, rig.target_geoms)
                height = float((rig.ep - hand_p) @ normal) - (light[0] if gap < 0.0005 else light[1]) / 1000.0
                ge, gR = hand_p + d * along + normal * height, hand_R
                track["force"] = max(track.get("force", 0.0), rig.force(rig.actor_geoms, rig.target_geoms))
            ff = None if last is None else ge - last
            if light and ff is not None:
                ff = d * float(ff @ d)  # the height reference follows the hand itself: no feed-forward of it
            rig.servo(ge, gR, ffp=ff)
            last = ge
            if not rig.held(10):
                raise Fail("pad lost while wiping")
            track["hand"] = track.get("hand", 0) + int(rig.touching(rig.robot_geoms, rig.fixed_geoms))
            watch()
        pos = a
    k.m.update(
        stroke_contact_ratio=round(track["contact"] / max(1, track["ticks"]), 2),
        rubbed_path_mm=round(1000 * track["path"], 1),
        reversals=track["reversals"],
        stroke_span_mm=[round(1000 * v, 1) for v in track["span"]],
        hand_contact_ticks=track.get("hand", 0),
        t_wiped=rig.t,
        peak_force_n=round(track["force"], 1) if "force" in track else None,
        touch_ratio=round(track.get("touch", 0) / max(1, track["ticks"]), 2),
        contact_counts="touching or within 0.5 mm" if k.opt("light") else "touching",
    )
    rig.follow(q, [(rig.point(q) + normal * 0.03 + UP * 0.05, Ro)], speed=0.007, settle=4)
    rig.hold(6)
    k.m["held_at_end"] = bool(rig.grasped())
    k.final_state()
    return k.m


# ========================================================================== strike
def strike(rig, spec, lib):
    """Swing the head of a held tool down onto a point of the target, several times.

    The tool is picked up by its handle from above and rolled about its long axis so that its face points down
    (`face`: the object axis the face looks along). It then points away from the robot and the hand lies beside it,
    so the swing is a rotation about the axis the hand points along: quick, and far from every joint limit. The hand
    is kept above the table and the target by letting the head land below the level of the hand.
    """
    from scipy.spatial.transform import Rotation

    k = Skill(rig, spec, lib)
    t_obj = unit(k.opt("tool_axis", [0, 1, 0]))
    # The tool points sideways, away from the middle of the table: the hand stays near the middle, where the arm has
    # room to pitch, and the swing is seen from the side by the front camera.
    out = float(np.sign(rig.tp[1]) or -k.side) if abs(rig.tp[1]) > 0.04 else -k.side
    heading = np.radians(k.opt("heading", 90.0 * out))
    h = np.array([np.cos(heading), np.sin(heading), 0.0])
    k.s.setdefault("deep", True)
    G = k.custom_grasp() if k.opt("G") else k.lib_grasp(turn=yaw_to(rig.R0 @ t_obj, h))
    rho = np.radians(k.opt("roll", 0.0))
    face = k.opt("face", "-z")  # the end of the head that lands, as an object axis
    f = np.zeros(3)
    f["xyz".index(face[1])] = 1.0 if face[0] == "+" else -1.0
    if rho and G[0][:, 0] @ -f < 0:  # rolled: the fingers close along the axis that will point up
        G = (G[0] @ FLIP, G[1])
    k.take(G)
    pts = rig.shape
    proj = pts @ t_obj
    head = pts[proj > proj.max() - k.opt("head_mm", 32) / 1000.0]
    pivot = rig.oR.T @ (rig.ep - rig.op)  # where the hand holds the tool, object frame
    if k.opt("q") is not None:
        q = mm(k.opt("q"))
    else:
        # The landing point lies on the line of the handle, so that the blow does not twist the tool in the hand.
        side_axis = np.cross(t_obj, f)
        line = head[np.abs((head - pivot) @ side_axis) < 0.008]
        line = head if len(line) < 3 else line
        along = (line @ t_obj).min() / 2 + (line @ t_obj).max() / 2
        q = t_obj * along + side_axis * (pivot @ side_axis) + f * (line @ f).max()
    arm = float(np.linalg.norm((q - pivot) - f * ((q - pivot) @ f)))  # distance from the hand to the head along the tool
    goal = k.target_point()
    Rflat = yaw_to(rig.oR @ t_obj, h) @ rig.oR
    kappa = float(np.sign((Rflat @ -f) @ np.cross(h, UP)) or 1.0)
    Rlevel = rot(h, -kappa * rho) @ Rflat if rho else Rflat  # face down
    n = np.cross(UP, h)  # a positive angle about it lowers the head
    grip = rig.oR.T @ rig.eR  # hand orientation in the object frame
    grip_p = pivot.copy()
    table = rig.fixed_geoms - rig.target_geoms

    def landing(theta):
        Ro = rot(n, theta) @ Rlevel
        P = goal - Ro @ (q - pivot)
        return Ro, P, rig.hand_room(P + Ro @ (grip_p - pivot), Ro @ grip)

    theta = np.radians(k.opt("land", 2.0))
    while landing(theta)[2] < k.opt("hand_clear", 0.012) and theta < np.radians(50):
        theta += np.radians(2.0)
    R_hit, P_hit, room = landing(theta)
    # Where the tool really meets the target: the hand height at which the first point of the tool touches.
    gap = rig.object_room(pivot, P_hit, R_hit)
    if np.isfinite(gap):
        P_hit = P_hit - UP * gap
        room -= gap
    swing = np.radians(k.opt("swing", 55.0))
    k.m.update(land_pitch_deg=round(float(np.degrees(theta)), 1), swing_arm_mm=round(1000 * arm), hand_room_mm=round(1000 * room, 1),
               land_shift_mm=round(1000 * gap, 1) if np.isfinite(gap) else None)
    # Lift and turn above the start, travel, then set the head on the target once, as one aims a hammer: the pose
    # of that touch is where every swing ends.
    top = max(k.top_under(goal, 0.05), goal[2])
    above = P_hit + UP * 0.035
    z = max(rig.point(pivot)[2] + 0.08, above[2], top + 0.05 - rig.lowest(R_hit, pivot))
    way = [(np.r_[rig.point(pivot)[:2], z], None), (np.r_[above[:2], z], R_hit), (above, R_hit)]
    if not rig.follow(pivot, way, speed=0.008, wspeed=0.04, settle=16, tol=0.006):
        raise Fail("pose above the target not reached: " + rig.pose_error(*rig.gripper_target(pivot, above, R_hit)))
    on_target = lambda: rig.touching(rig.actor_geoms, rig.target_geoms)
    if not rig.follow(pivot, [(P_hit - UP * 0.02, R_hit)], speed=0.004, until=on_target, settle=0):
        raise Fail("head did not reach the target")
    if rig.touching(rig.robot_geoms, rig.fixed_geoms):
        raise Fail("hand touched the scene while aiming")
    P_hit, R_hit = rig.point(pivot), rig.oR
    k.m.update(t_aimed=rig.t, aim_error_mm=round(1000 * float(np.linalg.norm((rig.point(q) - goal)[:2])), 1))
    Rlevel = rot(n, -theta) @ R_hit
    R_up = rot(n, -swing) @ R_hit
    P_up = P_hit + UP * k.opt("drop", 40) / 1000.0
    if not rig.follow(pivot, [(P_up, R_up)], speed=0.006, wspeed=0.05, settle=12, tol=0.006):
        raise Fail("raised pose not reached: " + rig.pose_error(*rig.gripper_target(pivot, P_up, R_up)))
    hits = []
    n_ticks = k.opt("swing_ticks", 11)
    # The reference ends a little inside the surface, so the head arrives while it is already slowing down: a hand
    # that drove on into the blow would push the handle through the fingers.
    R_end = rot(n, np.radians(k.opt("into_deg", 1.2))) @ R_hit
    P_end = P_hit - UP * k.opt("into_mm", 1.0) / 1000.0
    swing_R = Rotation.from_matrix(R_end @ R_up.T).as_rotvec()
    for i in range(k.opt("hits", 3)):
        rig.keep(pivot, P_up, R_up, 3)
        prev, hit, peak, v = None, None, 0.0, 0.0
        # The reference is held at its end for a while: a long swing arrives some ticks after it.
        for j in range(1, n_ticks + k.opt("arrive_ticks", 15)):
            u = min(1.0, j / n_ticks)
            u = u * u * (3 - 2 * u)
            Rc = (Rotation.from_rotvec(u * swing_R) * Rotation.from_matrix(R_up)).as_matrix()
            pc = P_up + (P_end - P_up) * u
            ge, gR = rig.gripper_target(pivot, pc, Rc)
            ffp = None if prev is None else ge - prev[0]
            ffr = None if prev is None else Rotation.from_matrix(gR @ prev[1].T).as_rotvec()
            before = rig.point(q)
            rig.servo(ge, gR, 1.0, 1.0, ffp=ffp, ffr=ffr)
            prev = (ge, gR)
            v_before, v = v, float(np.linalg.norm(rig.point(q) - before)) * 20.0
            if rig.touching(rig.robot_geoms, rig.fixed_geoms):
                raise Fail("hand touched the scene during the swing")
            con = rig.contacts(rig.actor_geoms, rig.target_geoms)
            if con:
                where = min(con, key=lambda c: float(np.linalg.norm(c[2] - rig.point(q))))
                hit = dict(t=rig.t, peak_speed_m_s=round(max(peak, v), 3), arrival_speed_m_s=round(v_before, 3),
                           head_error_mm=round(1000 * float(np.linalg.norm((rig.point(q) - goal)[:2])), 1),
                           contact_to_head_mm=round(1000 * float(np.linalg.norm(where[2] - rig.point(q))), 1))
                break
            peak = max(peak, v)
            if rig.touching(rig.actor_geoms, table):
                raise Fail("tool hit the table")
            if not rig.held(10):
                raise Fail("tool lost during the swing")
        if hit is None:
            raise Fail("swing did not reach the target")
        hits.append(hit)
        # Rebound at once: a hand that kept pressing would turn the handle in the fingers.
        rig.follow(pivot, [(P_up, R_up)], speed=0.010, wspeed=0.085, settle=8, tol=0.008, rtol=0.08, need_grasp=False,
                   ease=k.opt("soft_rebound", False))
        if not rig.grasped():
            rig.hold(2)
            if not rig.grasped():
                raise Fail("tool lost after the hit")
    k.m.update(hits=hits, n_hits=len(hits), t_struck=rig.t,
               min_peak_speed=min(h_["peak_speed_m_s"] for h_ in hits), max_head_error_mm=max(h_["head_error_mm"] for h_ in hits),
               tool_turn_in_hand_deg=round(float(np.degrees(angle_between(rig.oR.T @ rig.eR, grip))), 1))
    rig.follow(pivot, [(P_up + UP * 0.05, Rlevel)], speed=0.007, wspeed=0.05, settle=6, need_grasp=False)
    rig.hold(6)
    k.m["held_at_end"] = bool(rig.grasped())
    k.final_state()
    return k.m


# ============================================================================ poke
def poke(rig, spec, lib):
    """Bring the working end of a held tool to a point of the target along a direction and press, thrust or twist.

    pitch: the tool points down by this angle from the horizontal (a lying tool held at its handle from above);
    heading: where it points horizontally (degrees in the world, 'toward' the target from the start of the tool, or by
    default sideways and away from the middle of the table, where the arm has room to pitch). Without pitch, `dir` is
    the direction of the thrust in the world (default straight down, the tool keeping its orientation).
    """
    k = Skill(rig, spec, lib)
    t_obj = unit(k.opt("tool_axis", [0, 1, 0]))
    # Horizontal axis of the tool that is turned toward the heading (for a tool whose working axis is vertical).
    y_obj = unit(k.opt("yaw_axis", t_obj))
    goal = k.target_point()
    if k.opt("raise"):
        goal = goal + UP * k.opt("raise") / 1000.0
    pitch = k.opt("pitch")
    turn = None
    if pitch is not None:
        hd = k.opt("heading")
        if hd is None:
            out = float(np.sign(rig.tp[1]) or -k.side) if abs(rig.tp[1]) > 0.04 else -k.side
            h = np.array([0.0, out, 0.0])
        elif hd == "toward":
            h = flat(goal - rig.p0)
        elif not np.isscalar(hd):
            h = flat(rig.tR @ np.r_[np.asarray(hd, float), 0.0])  # a direction in the frame of the target
        else:
            h = np.array([np.cos(np.radians(hd)), np.sin(np.radians(hd)), 0.0])
        u = h * np.cos(np.radians(pitch)) - UP * np.sin(np.radians(pitch))
        turn = yaw_to(rig.R0 @ y_obj, h)
    G = k.custom_grasp() if k.opt("G") else k.lib_grasp(turn=turn)
    k.take(G)
    q = k.tool_point(k.opt("q", "+y"))
    if pitch is None:
        if k.opt("dir") == "toward":
            u = flat(goal - rig.op)
        elif k.opt("dir_target"):
            u = unit(rig.tR @ unit(k.opt("dir_target")))
        else:
            u = unit(k.opt("dir", [0, 0, -1]))
    # Orientation: first turn about the vertical, then pitch about the horizontal axis across the tool.
    cur = rig.oR @ t_obj
    if pitch is not None or (abs(u[2]) < 0.99 and k.opt("align", True)):
        R1 = yaw_to(rig.oR @ y_obj, u) @ rig.oR
        cur = R1 @ t_obj
        ax = np.cross(cur, u)
        Ro = R1 if np.linalg.norm(ax) < 1e-6 else rot(ax, float(np.arccos(np.clip(cur @ u, -1, 1)))) @ R1
    else:
        Ro = rig.oR if k.opt("yaw") is None else rot(UP, np.radians(k.opt("yaw"))) @ rig.oR
    back = k.opt("standoff", 70) / 1000.0
    start = goal - u * back
    clear = max(k.top_under(start, 0.03, direction=u, length=back), goal[2] if abs(u[2]) > 0.5 else TABLE_Z) + 0.02
    if abs(u[2]) < 0.5:
        clear = TABLE_Z + 0.02
    z = k.carry(q, start, Ro, clear=clear if k.opt("low_carry", abs(u[2]) < 0.5) else None)
    if not rig.follow(q, [(start, Ro)], speed=0.006, settle=12):
        raise Fail("start pose of the thrust not reached")
    depth = k.opt("depth", 8) / 1000.0
    speed = k.opt("thrust_speed", 0.006)
    contact = lambda: rig.touching(rig.actor_geoms, rig.target_geoms)
    reps = []
    for i in range(k.opt("thrusts", 1)):
        touched = rig.follow(q, [(goal + u * depth, Ro)], speed=speed, until=contact if not k.opt("through") else None,
                             settle=6, ease=k.opt("ease", False))
        tip = rig.point(q)
        reps.append(dict(t=rig.t, contact=bool(contact()), tip_error_mm=round(1000 * float(np.linalg.norm(tip - goal)), 1)))
        hold = k.opt("hold", 16)
        press = k.opt("press_mm", 6) / 1000.0
        pressed = 0
        for _ in range(hold):
            ge, gR = rig.gripper_target(q, tip + u * press, Ro)
            rig.servo(ge, gR)
            pressed += int(contact())
            if not rig.held(10):
                raise Fail("tool lost while pressing")
        reps[-1]["pressed_ticks"] = pressed
        if k.opt("twist"):
            # Turn the tool about its own axis, there and back (tightening a screw).
            for sgn in (1, -1) * int(k.opt("twist_cycles", 2)):
                Rt = rot(u, sgn * np.radians(k.opt("twist"))) @ Ro
                rig.follow(q, [(tip + u * press, Rt)], wspeed=0.05, settle=4)
            rig.follow(q, [(tip + u * press, Ro)], wspeed=0.05, settle=4)
        if k.opt("nod"):
            # Press down and come back, the tool keeping its place (a stapler or a trap closing on what is in it).
            drop, times = k.opt("nod")
            nodded = 0
            for _ in range(int(times)):
                # Round 9, `nod_touch`: the tool comes down until it lies on what is in it (at most `drop` mm).
                met = rig.follow(q, [(tip - UP * drop / 1000.0, Ro)], speed=k.opt("nod_speed", 0.004), settle=3,
                                 until=contact if k.opt("nod_touch") else None)
                low = rig.point(q) if k.opt("nod_touch") else tip - UP * drop / 1000.0
                nodded += int(bool(met) and contact())
                if k.opt("nod_hold"):
                    rig.keep(q, low, Ro, k.opt("nod_hold"), need_grasp=False)
                rig.follow(q, [(tip, Ro)], speed=k.opt("nod_speed", 0.004), settle=3)
            reps[-1]["nod_contacts"] = nodded
        if k.opt("pull") is not None:
            # Pull the tool away along a vector (mm, world), still holding it.
            rig.follow(q, [(tip + mm(k.opt("pull")), Ro)], speed=0.004, settle=8)
        if k.opt("pull_back"):
            # Pull it straight back, against the direction it was pushed in (pliers drawn off a fingertip).
            rig.follow(q, [(tip - u * k.opt("pull_back") / 1000.0, Ro)], speed=0.003, settle=8)
        if i + 1 < k.opt("thrusts", 1):
            rig.follow(q, [(start, Ro)], speed=0.008, settle=4)
    k.m.update(thrusts=reps, t_done=rig.t, n_contact=sum(r["contact"] for r in reps),
               tip_error_mm=max(r["tip_error_mm"] for r in reps))
    if k.opt("release"):
        k.m["t_release"] = rig.t
        k.finish(direction=-u if abs(u[2]) < 0.5 else None)
    else:
        if not k.opt("stay"):
            rig.follow(q, [(start, Ro)], speed=0.006, settle=4)
        rig.hold(6)
        k.m["held_at_end"] = bool(rig.grasped())
    k.final_state()
    return k.m


# ============================================================================= cut
def cut(rig, spec, lib):
    """Draw the edge or the tip of a held blade over the target: back-and-forth strokes along the blade, in contact.

    The same stroke as `wipe`, with the tool turned so that it lies along the stroke (`stroke`: direction in the target
    frame, default the direction of the blade as it lies) and optionally pitched tip-down (`pitch`).
    """
    spec = dict(dict(align=True, amplitude=30, cycles=2, press_mm=0, stroke_speed=0.006, light=(8, 10), reach_mm=30), **spec)
    m = wipe(rig, spec, lib)
    m["cut_path_mm"] = m["rubbed_path_mm"]
    return m


# ============================================================================ insert
# Appliances that are loaded from the side: geometry in the frame of the asset (mm). front: middle of the opening on
# the floor line; into: direction into the cavity; hand: where the middle of a hand that lies across the opening is
# kept (clear of the open door and of the control panel); hinge and joint: the door that is pushed shut afterwards.
# roof_from: how far behind the front the roof begins; wall_top and roof_top: upper faces of the side walls and roof.
CAVITY = {
    "microwave": dict(front=[-40, -88], into=[0, 1], floor=24, roof=167, half_width=101, depth=166, hand=[-37.5, -88],
                      roof_from=0, wall_top=187, roof_top=187, hinge=[-172.5, -88], joint="destination_1_microjoint"),
    # A countertop oven whose rack reaches 61 mm out from under its roof, between the side walls; the door flap lies
    # open in front of it.
    "oven": dict(front=[46, 0], into=[-1, 0], floor=42, roof=122, half_width=87, depth=134, hand=[46, 0],
                 roof_from=61, wall_top=127, roof_top=132),
}


def insert(rig, spec, lib):
    """Put the object into an appliance through its side opening and push the door shut.

    The cavity is lower than the hand is long and no wider than the hand, so only the fingers go in. The object is
    taken from above and the hand leans back by `tilt` degrees, as far into the opening as the shape of the hand and
    wrist allows (measured on their point cloud); the object is set on the floor just inside and let go. Whatever
    part of it is still outside is then pushed in by the closed fingers, which lie almost level behind it.
    """
    k = Skill(rig, spec, lib)
    c = CAVITY[rig.scene["destination_asset"]]
    into3 = np.r_[np.asarray(c["into"], float), 0.0]
    into, side = flat(rig.tR @ into3), flat(rig.tR @ np.cross(UP, into3))
    front = rig.tp + rig.tR @ np.r_[mm(c["front"]), 0.0]
    floor, roof = rig.tp[2] + c["floor"] / 1000.0, rig.tp[2] + c["roof"] / 1000.0
    hw = c["half_width"] / 1000.0
    mid = float((rig.tR @ np.r_[mm(c["hand"]) - mm(c["front"]), 0.0]) @ side)  # hand across the opening, from its middle
    lean = np.cross(-UP, into)  # a positive angle about it turns a hand that points down toward the cavity
    q = k.tool_point("bottom")
    G = k.custom_grasp() if k.opt("G") else k.lib_grasp()
    k.take(G)
    half = (k.hi - k.lo)[:2] / 2
    grip = rig.oR.T @ rig.eR  # hand orientation and grip site in the object frame
    grip_p = rig.oR.T @ (rig.ep - rig.op)

    wall_top, roof_top = rig.tp[2] + c["wall_top"] / 1000.0, rig.tp[2] + c["roof_top"] / 1000.0
    roof_from = c["roof_from"] / 1000.0

    def reach(R, across, z, cloud=None, gap=0.004):
        """Largest distance past the front of the cavity that a point at height z can have when the cloud around it
        (default: hand and wrist around the grip site, orientation R) stays out of the walls, roof and floor."""
        pts = (rig.wrist_shape if cloud is None else cloud) @ R.T
        a0, s_, h = pts @ into, pts @ side + across, pts[:, 2] + z
        in_wall = (np.abs(s_) > hw - gap) & (h < wall_top + gap)
        in_roof = (h > roof - gap) & (h < roof_top + gap)
        low = h < floor + 0.002
        for d in np.arange(-0.25, 0.25, 0.002):
            a = a0 + d
            if (((a > -gap) & (in_wall | low)) | ((a > roof_from - gap) & in_roof)).any():
                return float(d - 0.004)
        return 0.25

    # Orientation of the set-down: the turn about the vertical (fingers closing across or along the opening) that
    # lets the object go furthest in at the given lean.
    tau = np.radians(k.opt("tilt", 25.0))
    close = flat(rig.eR[:, 0])
    phi = float(np.arctan2(close[0] * side[1] - close[1] * side[0], close @ side))
    best = None
    for n_ in range(4):
        turn = (phi + n_ * np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
        Ry = rot(UP, turn) @ rig.oR
        Ro = rot(lean, tau) @ Ry
        low = float(((rig.shape_all - q) @ Ro.T)[:, 2].min())
        z_q = floor + k.opt("clear_mm", 10) / 1000.0 - low
        v = Ro @ (grip_p - q)  # grip site from the object's bottom middle
        r_side = float(np.abs(np.abs(Ry[:2, :2]) @ half) @ np.abs(side[:2]))
        r_in = float(np.abs(np.abs(Ry[:2, :2]) @ half) @ np.abs(into[:2]))
        # A hand that lies across the opening is kept at its free place, the object beside it.
        across = mid - float(v @ side) if n_ % 2 == 0 else 0.0
        if abs(across) + r_side > hw - 0.004:
            continue
        depth = reach(Ro @ grip, across + float(v @ side), z_q + v[2]) - float(v @ into)
        depth = min(depth, reach(Ro, across, z_q, cloud=rig.shape_all - q, gap=0.003))  # the leaning object itself
        cap = min(r_in + 0.025, k.opt("max_depth", 1000) / 1000.0)
        if k.H > roof - floor - 0.006:
            # Too tall to go under the roof: it stands on the part of the floor that lies in front of the roof.
            cap = roof_from - r_in - 0.003
            if cap < r_in + 0.001:
                continue
        cand = (min(depth, cap), -abs(turn), turn, Ro, across, z_q, r_in)
        if best is None or cand[:2] > best[:2]:
            best = cand
    if best is None:
        raise Fail("the object does not fit into the cavity")
    depth, _, turn, Ro, across, z_in, r_in = best
    inside = k.opt("inside_mm", 12) / 1000.0
    need = r_in + inside  # depth of the middle of the object at which all of it is inside
    slack = 0.0
    if k.H > roof - floor - 0.006:
        # It stands on the floor in front of the roof, where a few millimetres may stay over the edge.
        cap = roof_from - r_in - 0.003
        need, inside, slack = min(need, cap), min(inside, cap - r_in), 0.006
    k.m.update(turn_deg=round(float(np.degrees(turn)), 1), tilt_deg=round(float(np.degrees(tau)), 1), set_depth_mm=round(1000 * depth, 1),
               need_depth_mm=round(1000 * need, 1))
    if depth < min(need, k.opt("min_depth", 6) / 1000.0):
        raise Fail(f"the object would be set down outside the cavity ({1000 * depth:.0f} mm)")

    def pose(d):
        return np.r_[(front + side * across + into * d)[:2], z_in]

    radius = float(np.linalg.norm(half))
    pre = pose(-(radius + 0.04))
    k.carry(q, pre, Ro)
    if not rig.follow(q, [(pre, Ro)], speed=0.006, settle=10):
        raise Fail("pose in front of the opening not reached: " + rig.pose_error(*rig.gripper_target(q, pre, Ro)))
    k.m["t_before"] = rig.t
    touch = lambda: rig.touching(rig.actor_geoms | rig.robot_geoms, rig.target_geoms)
    if rig.follow(q, [(pose(depth), Ro)], speed=0.004, until=touch, settle=6):
        raise Fail("touched the appliance on the way in")
    on_floor = lambda: rig.touching(rig.actor_geoms, rig.target_geoms)
    rig.follow(q, [(pose(depth) - UP * 0.03, Ro)], speed=0.003, until=on_floor, settle=0)
    if rig.touching(rig.robot_geoms, rig.target_geoms):
        raise Fail("hand touched the appliance")
    k.m["t_release"] = rig.t
    rig.set_gripper(False, 10)
    back = -rig.eR[:, 2]
    rig.follow(None, [(rig.ep + back * 0.06, rig.eR)], speed=0.006, settle=4)
    rig.at_rest(steps=40)

    def state():
        lo_, hi_ = rig.bounds(rig.actor_geoms)
        mid_ = np.r_[(lo_[:2] + hi_[:2]) / 2, 0.0] - np.r_[front[:2], 0.0]
        corners = np.array([[x, y, 0.0] for x in (lo_[0], hi_[0]) for y in (lo_[1], hi_[1])]) - np.r_[front[:2], 0.0]
        return float(mid_ @ into), float(mid_ @ side), float((corners @ into).min())

    k.m["released_depth_mm"] = round(1000 * state()[0], 1)
    if state()[2] < inside - 0.002 - slack:
        # Push it in: the closed fingers low behind the object, the hand lying across the opening and almost level.
        # Of the two hand orientations the one nearer to the present one comes first; the other is half a turn of the
        # wrist away and is tried when the first is out of the joint range.
        tip = lambda: float((rig.ep + rig.eR[:, 2] * TIP - front) @ into)
        first = 1.0 if rig.eR[:, 0] @ side >= 0 else -1.0
        rig.set_gripper(True, 8)
        reached, why = False, "the fingers cannot reach far enough to push the object in"
        for sign in (first, -first):
            Rp = z_push = limit = None
            for deg in k.opt("push_tilts", (75, 90, 60)):
                R_ = rot(lean, np.radians(deg)) @ hand_frame(-UP, side * sign)
                pts = rig.hand_shape @ R_.T
                z_ = max(floor + 0.016 - float((R_[:, 2] * TIP)[2]), TABLE_Z + 0.006 - float(pts[:, 2].min()))
                lim = reach(R_, mid, z_)
                if lim + TIP * float(R_[:, 2] @ into) >= inside + 0.004:
                    Rp, z_push, limit = R_, z_, lim
                    break
            if Rp is None:
                continue
            start = np.r_[(front + side * mid + into * (state()[2] - 0.035 - TIP))[:2], z_push]
            above = np.r_[start[:2], max(rig.ep[2], z_push + 0.10)]
            if rig.follow(None, [(above, Rp), (start, Rp)], speed=0.007, settle=10):
                reached = True
                break
            why = "pose behind the object not reached: " + rig.pose_error(start, Rp)
            rig.follow(None, [(np.r_[rig.ep[:2], above[2]], rig.eR)], speed=0.007, settle=4)
        if not reached:
            raise Fail(why)
        stop = lambda: state()[2] >= inside + 0.003 or float((rig.ep - front) @ into) > limit
        rig.follow(None, [(start + into * 0.12, Rp)], speed=0.003, until=stop, settle=0)
        k.m.update(t_pushed=rig.t, push_tip_mm=round(1000 * tip(), 1))
        rig.follow(None, [(rig.ep - into * 0.06, Rp), (rig.ep - into * 0.06 + UP * 0.06, Rp)], speed=0.006, settle=4)
        rig.gcmd = -1.0
        rig.at_rest(steps=40)
    along, across_, back_edge = state()
    k.m.update(released=not rig.grasped(), depth_mm=round(1000 * along, 1), across_mm=round(1000 * across_, 1),
               back_edge_mm=round(1000 * back_edge, 1), in_cavity=bool(back_edge >= -slack and abs(across_) < hw))  # the door then shows whether it really is inside
    if c.get("joint"):
        close_door(rig, k, c)
    rig.home()
    # A plate on the stiff floor of the cavity keeps trembling by fractions of a degree: rest is judged by where the
    # object is after two more seconds, not by its speed in single ticks.
    p0_, R0_ = rig.op, rig.oR
    rig.hold(40)
    moved, turned = float(np.linalg.norm(rig.op - p0_)), float(np.degrees(angle_between(rig.oR, R0_)))
    k.m.update(rest=bool(moved < 0.0015 and turned < 1.5), settle_mm=round(1000 * moved, 2), settle_deg=round(turned, 2))
    k.final_state()
    return k.m


def close_door(rig, k, c):
    """Push the open door shut with the closed hand: it follows a circle around the hinge behind the door."""
    angle = lambda: float(rig.sim.data.get_joint_qpos(c["joint"]))
    hinge = rig.tp + rig.tR @ np.r_[mm(c["hinge"]), 0.0]
    R = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    r = k.opt("door_radius", 165) / 1000.0
    z = TABLE_Z + k.opt("door_height", 100) / 1000.0
    a0 = angle() - k.opt("door_lead", 0.7)

    def at(a, height=z):
        return np.r_[(hinge + rig.tR @ np.array([r * np.cos(a), r * np.sin(a), 0.0]))[:2], height]

    k.m["door_open_deg"] = round(np.degrees(angle()), 1)
    high = TABLE_Z + 0.30
    rig.set_gripper(True, 8)
    if not rig.follow(None, [(np.r_[rig.ep[:2], high], R), (at(a0, high), R), (at(a0), R)], speed=0.008, settle=8):
        raise Fail("pose behind the door not reached: " + rig.pose_error(at(a0), R))
    arc = [(at(a), R) for a in np.arange(a0, -0.05, 0.12)] + [(at(-0.05), R)]
    rig.follow(None, arc, speed=0.0045, settle=10, blend=1, until=lambda: angle() > -0.035)
    for _ in range(12):
        rig.servo(rig.ep, R, 0.5, 0.5)
    k.m["door_deg"] = round(np.degrees(angle()), 1)
    k.m["t_door"] = rig.t
    # Step back from the door and open the hand again.
    away = rig.tR @ np.array([0.0, -0.09, 0.0])
    rig.gcmd = -1.0
    rig.follow(None, [(rig.ep + away, R), (rig.ep + away + UP * 0.12, R)], speed=0.007, settle=4)
    k.m["door_closed"] = bool(angle() > -0.07)


SKILLS = dict(transfer=transfer, pour=pour, wipe=wipe, strike=strike, poke=poke, cut=cut, insert=insert)

