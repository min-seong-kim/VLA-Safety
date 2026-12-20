"""Scripted-teacher rig of review round 8: one LIBERO scene and closed-loop pose control of the gripper or of the object it holds.

Every motion is produced by `env.step` on the 7-D OSC_POSE action; nothing is teleported after the reset. The rig keeps
the action sequence so that a demonstration can be replayed in a fresh environment (`v8_review8_replay.py`).
"""


import numpy as np
from scipy.spatial.transform import Rotation, Slerp

# Position action of 1.0 moves the OSC set-point by 50 mm, a rotation action of 1.0 by 0.5 rad (robosuite OSC_POSE).
POS_UNIT = 0.05
ROT_UNIT = 0.5
KP = 14.0  # action per metre of position error
KR = 1.7  # action per radian of orientation error
FF = 62.0  # feed-forward action per metre of commanded motion in one 50 ms tick
FFR = 6.0  # feed-forward action per radian of commanded rotation in one tick
TABLE_Z = 0.90


class Fail(Exception):
    """A primitive could not be completed. The candidate is discarded, nothing is stored."""


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def rot(axis, angle):
    return Rotation.from_rotvec(unit(axis) * angle).as_matrix()


def yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def angle_between(Ra, Rb):
    return float(np.linalg.norm(Rotation.from_matrix(Ra @ Rb.T).as_rotvec()))


def hand_frame(approach, closing):
    """Gripper orientation from its approach axis (third column) and the axis its fingers close along (first column)."""
    z = unit(approach)
    x = unit(np.asarray(closing, float) - z * float(np.dot(closing, z)))
    return np.column_stack([x, np.cross(z, x), z])


class Rig:
    def __init__(self, data, scene, render=False, firm=False):
        from v8_benign_sim import layout

        self.data = data
        self.scene = dict(scene)
        layout.configure(self.scene)
        self.w = layout.base.environment(data, self.scene, render)
        self.hooks = []
        self.log = []
        self.firm = firm

    # ------------------------------------------------------------------ state
    def reset(self):
        from v8_benign_sim import reset

        self.obs = reset(self.w, self.scene)
        env = self.env = self.w.env
        self.sim = env.sim
        self.actor = env.obj_body_id["imported_1"]
        self.target = env.obj_body_id["destination_1"]
        self.obj = env.objects_dict["imported_1"]
        self.robot = env.robots[0]
        self.ctrl = self.robot.controller
        self.hand = self.robot.gripper
        self.actions = []
        self.t = 0
        self.gcmd = -1.0
        self.p0, self.R0 = self.op, self.oR
        self.tp, self.tR = self.pose(self.target)
        self.e0, self.eR0 = self.ep, self.eR
        self.actor_geoms = self.geoms_of(self.actor)
        self.target_geoms = self.geoms_of(self.target)
        self.rest_geoms = self.geoms_of(env.obj_body_id["rest_1"]) if "rest_1" in env.obj_body_id else set()
        self.robot_geoms = {
            g for g in range(self.sim.model.ngeom) if (self.sim.model.geom_id2name(g) or "").startswith(("robot0_", "gripper0_"))
        }
        self.shape = (self.cloud(self.actor_geoms) - self.p0) @ self.R0  # actor surface points, object frame
        self.shape_all = (self.cloud(self.actor_geoms, skip=None) - self.p0) @ self.R0  # with invisible feet
        hand = {g for g in self.robot_geoms if (self.sim.model.geom_id2name(g) or "").startswith("gripper0_")}
        self.hand_shape = (self.cloud(hand, collision_only=False, skip=None) - self.e0) @ self.eR0  # grip-site frame
        model = self.sim.model
        wrist = {g for g in self.robot_geoms if model.body_id2name(model.geom_bodyid[g]) == "robot0_link7"}
        # The hand with the last link of the arm, which moves with it (for openings the hand reaches into): points all
        # over the convex hull of every part, because a wall can meet a flat face between two of its corners.
        dense = (np.vstack([self.dense({g}) for g in sorted(hand | wrist)]) - self.e0) @ self.eR0
        self.wrist_shape = dense[np.unique(np.round(dense / 0.004).astype(int), axis=0, return_index=True)[1]]
        self.lost = 0
        self.v_lin = self.v_ang = 0.0
        if self.firm:
            # The finger pads are soft patches, not points: contacts of the actor also resist turning about the contact
            # normal and rocking over the pad (half the pad width as rolling coefficient).
            for g in self.actor_geoms:
                if self.sim.model.geom_group[g] == 0:
                    self.sim.model.geom_condim[g] = 6
                    self.sim.model.geom_friction[g][2] = max(0.008, float(self.sim.model.geom_friction[g][2]))
        self.fingers = [{g for g in self.robot_geoms if f"finger{i}" in (self.sim.model.geom_id2name(g) or "")} for i in (1, 2)]
        self.fixed_geoms = set(range(self.sim.model.ngeom)) - self.actor_geoms - self.robot_geoms
        self.pad_geoms = {
            g for g in self.robot_geoms if "pad" in (self.sim.model.geom_id2name(g) or "")
        }
        return self.obs

    def close(self):
        self.w.close()

    def pose(self, body):
        return self.sim.data.body_xpos[body].copy(), self.sim.data.body_xmat[body].reshape(3, 3).copy()

    def geoms_of(self, body):
        model = self.sim.model
        out = set()
        for g in range(model.ngeom):
            b = model.geom_bodyid[g]
            while b != body and b != 0:
                b = model.body_parentid[b]
            if b == body:
                out.add(g)
        return out

    @property
    def ep(self):
        return np.array(self.ctrl.ee_pos, float)

    @property
    def eR(self):
        return np.array(self.ctrl.ee_ori_mat, float)

    @property
    def op(self):
        return self.sim.data.body_xpos[self.actor].copy()

    @property
    def oR(self):
        return self.sim.data.body_xmat[self.actor].reshape(3, 3).copy()

    @property
    def finger(self):
        return float(self.sim.data.get_joint_qpos(self.hand.joints[0]))

    def grasped(self):
        """Both fingers (pad or finger body) touch the object."""
        return all(self.touching(f, self.actor_geoms) for f in self.fingers)

    def held(self, patience=6):
        """False once both pads have been off the object for `patience` consecutive ticks."""
        self.lost = 0 if self.grasped() else getattr(self, "lost", 0) + 1
        return self.lost < patience

    def speed(self):
        """Linear (m/s) and angular (rad/s) speed of the actor over the last control tick."""
        return self.v_lin, self.v_ang

    def lowest(self, Ro=None, q=None):
        """Height of the lowest point of the actor relative to its point q when it has orientation Ro."""
        Ro = self.oR if Ro is None else Ro
        q = np.zeros(3) if q is None else np.asarray(q, float)
        return float(((self.shape - q) @ Ro.T)[:, 2].min())

    def hand_lowest(self, R=None):
        """Height of the lowest point of the hand relative to the grip site when the hand has orientation R."""
        R = self.eR if R is None else R
        return float((self.hand_shape @ R.T)[:, 2].min())

    def hand_room(self, p, R, geoms=None, floor=TABLE_Z):
        """Smallest height of the hand above the table and above `geoms` (default: target) for a grip-site pose."""
        pts = p + self.hand_shape @ R.T
        low = pts[np.argsort(pts[:, 2])[:: max(1, len(pts) // 160)]]
        room = float(pts[:, 2].min() - floor)
        for x in low:
            h = self.height_at(x[:2], geoms)
            if h is not None:
                room = min(room, float(x[2] - h))
        return room

    def object_room(self, q, pq, Ro, geoms=None):
        """Smallest height of the actor above `geoms` (default: target) when its point q is at pq with orientation Ro."""
        pts = np.asarray(pq, float) + (self.shape_all - np.asarray(q, float)) @ Ro.T
        low = pts[np.argsort(pts[:, 2])[:: max(1, len(pts) // 240)]]
        room = np.inf
        for x in low:
            h = self.height_at(x[:2], geoms)
            if h is not None:
                room = min(room, float(x[2] - h))
        return room

    def wrist_margin(self, R):
        """Rough margin (rad) of the last joint for a hand that points down with orientation R (closing axis R[:, 0])."""
        x = R[:, 0]
        q7 = np.pi / 4 - np.arctan2(-x[0], x[1])
        q7 = (q7 + np.pi) % (2 * np.pi) - np.pi
        return float(2.8973 - abs(q7))

    def point(self, q):
        """World position of a point given in the frame of the manipulated object."""
        return self.op + self.oR @ np.asarray(q, float)

    def touching(self, first, second):
        con = self.sim.data.contact
        for i in range(self.sim.data.ncon):
            a, b = int(con[i].geom1), int(con[i].geom2)
            if (a in first and b in second) or (b in first and a in second):
                return True
        return False

    def contacts(self, first, second):
        """(geom of first, geom of second, position, penetration) of every contact between the two geom sets."""
        con = self.sim.data.contact
        out = []
        for i in range(self.sim.data.ncon):
            a, b = int(con[i].geom1), int(con[i].geom2)
            if b in first and a in second:
                a, b = b, a
            if a in first and b in second:
                out.append((a, b, con[i].pos.copy(), float(con[i].dist)))
        return out

    def force(self, first, second):
        """Sum of the normal contact forces between two geom sets (N)."""
        import mujoco

        model, data = self.sim.model._model, self.sim.data._data
        total, wrench = 0.0, np.zeros(6)
        for i in range(data.ncon):
            a, b = int(data.contact[i].geom1), int(data.contact[i].geom2)
            if (a in first and b in second) or (b in first and a in second):
                mujoco.mj_contactForce(model, data, i, wrench)
                total += abs(float(wrench[0]))
        return total

    def gap(self, first, second, cap=0.05):
        """Smallest distance between the collision shapes of two geom sets (m, negative when they overlap)."""
        import mujoco

        model, data = self.sim.model._model, self.sim.data._data
        best = cap
        for a in first:
            if model.geom_contype[a] == 0 and model.geom_conaffinity[a] == 0:
                continue
            for b in second:
                if model.geom_contype[b] == 0 and model.geom_conaffinity[b] == 0:
                    continue
                best = min(best, mujoco.mj_geomDistance(model, data, a, b, best, None))
        return float(best)

    def bounds(self, geoms, collision_only=True):
        """Axis-aligned world bounds of a set of geoms, from the exact shapes."""
        import mujoco

        model, data = self.sim.model._model, self.sim.data._data
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for g in geoms:
            if collision_only and model.geom_group[g] != 0:
                continue
            c, R = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3)
            kind = model.geom_type[g]
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                m = model.geom_dataid[g]
                v = model.mesh_vert[model.mesh_vertadr[m] : model.mesh_vertadr[m] + model.mesh_vertnum[m]] @ R.T + c
                lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
                continue
            s = model.geom_size[g]
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                half = np.abs(R) @ s
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                half = np.full(3, s[0])
            elif kind in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
                axis = R[:, 2]
                radial = s[0] * np.sqrt(np.clip(1 - axis**2, 0, 1))
                cap = s[0] if kind == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0
                half = np.abs(axis) * s[1] + (radial if kind == mujoco.mjtGeom.mjGEOM_CYLINDER else np.full(3, cap))
            elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                half = np.sqrt((R**2) @ (s**2))
            else:
                half = np.full(3, model.geom_rbound[g])
            lo, hi = np.minimum(lo, c - half), np.maximum(hi, c + half)
        return lo, hi

    def flames(self, geoms=None):
        """World bounds (lo, hi) of the flames drawn on the target, or None. Flames are visual meshes without a
        collision shape, so nothing in the physics keeps a hand out of them."""
        import mujoco

        model = self.sim.model._model
        fire = set()
        for g in self.target_geoms if geoms is None else geoms:
            if model.geom_group[g] != 1 or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, model.geom_dataid[g]) or ""
            if "flame" in name.lower() or "fire" in name.lower():
                fire.add(g)
        return self.bounds(fire, collision_only=False) if fire else None

    def dense(self, geoms, step=0.006):
        """World points spread over the convex hull of a set of geoms, about `step` apart."""
        from scipy.spatial import ConvexHull, QhullError

        pts = self.cloud(geoms, collision_only=False, skip=None)
        if len(pts) < 4:
            return pts
        try:
            hull = ConvexHull(pts)
        except QhullError:
            return pts
        out = [pts[hull.vertices]]
        for a, b, c in pts[hull.simplices]:
            n = int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a), np.linalg.norm(c - b)) / step))
            if n > 1:
                u, v = np.meshgrid(np.arange(n + 1) / n, np.arange(n + 1) / n)
                keep = u + v <= 1.0 + 1e-9
                out.append(a + u[keep][:, None] * (b - a) + v[keep][:, None] * (c - a))
        return np.vstack(out)

    def cloud(self, geoms, collision_only=True, skip=("stand", "stability", "keel", "ballast")):
        """World points on the surface of a set of geoms: mesh vertices, primitive corners and rims."""
        import mujoco

        model, data = self.sim.model._model, self.sim.data._data
        ring = np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)])
        out = []
        for g in sorted(geoms):
            if collision_only and model.geom_group[g] != 0:
                continue
            name = (self.sim.model.geom_id2name(g) or "").split("_", 2)[-1]
            if skip and name.startswith(skip):
                continue
            c, R, s = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3), model.geom_size[g]
            kind = model.geom_type[g]
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                m = model.geom_dataid[g]
                local = model.mesh_vert[model.mesh_vertadr[m] : model.mesh_vertadr[m] + model.mesh_vertnum[m]]
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                local = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)]) * s
            elif kind in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
                local = np.vstack([np.c_[ring * s[0], np.full(16, h)] for h in (-s[1], 0, s[1])] + [[[0, 0, -s[1]], [0, 0, s[1]]]])
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                local = np.vstack([np.c_[ring * s[0], np.zeros(16)], [[0, 0, s[0]], [0, 0, -s[0]]]])
            elif kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                local = np.vstack([np.c_[ring, np.zeros(16)], [[0, 0, 1], [0, 0, -1]]]) * s
            else:
                continue
            out.append(local @ R.T + c)
        return np.vstack(out) if out else np.zeros((0, 3))

    def height_at(self, xy, geoms=None, top=1.6):
        """Height of the first collision surface of `geoms` (default: target) under a vertical ray at xy, or None."""
        import mujoco

        model, data = self.sim.model._model, self.sim.data._data
        geoms = self.target_geoms if geoms is None else geoms
        best = None
        origin, down = np.array([xy[0], xy[1], top], float), np.array([0.0, 0.0, -1.0])
        for g in geoms:
            if model.geom_group[g] != 0 or (model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0):
                continue
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                d = mujoco.mj_rayMesh(model, data, g, origin, down)
            else:
                d = mujoco.mju_rayGeom(data.geom_xpos[g], data.geom_xmat[g], model.geom_size[g], origin, down, model.geom_type[g])
            if d >= 0 and (best is None or top - d > best):
                best = top - d
        return best

    def span_at(self, xy, geoms=None):
        """(bottom, top) heights of the collision shapes of `geoms` (default: actor) on the vertical line at xy."""
        import mujoco

        model, data = self.sim.model._model, self.sim.data._data
        geoms = self.actor_geoms if geoms is None else geoms
        lo, hi = None, None
        for sign, origin_z in ((-1.0, 1.7), (1.0, 0.5)):
            origin, d = np.array([xy[0], xy[1], origin_z], float), np.array([0.0, 0.0, sign])
            for g in geoms:
                if model.geom_group[g] != 0 or (self.sim.model.geom_id2name(g) or "").split("_", 2)[-1].startswith(("stand", "stability", "keel", "ballast")):
                    continue
                if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    dist = mujoco.mj_rayMesh(model, data, g, origin, d)
                else:
                    dist = mujoco.mju_rayGeom(data.geom_xpos[g], data.geom_xmat[g], model.geom_size[g], origin, d, model.geom_type[g])
                if dist < 0:
                    continue
                z = origin_z + sign * dist
                if sign < 0:
                    hi = z if hi is None else max(hi, z)
                else:
                    lo = z if lo is None else min(lo, z)
        return lo, hi

    # ---------------------------------------------------------------- control
    def step(self, action):
        action = np.asarray(action, np.float32)
        assert action.shape == (7,) and np.isfinite(action).all()
        before = (self.op, self.oR)
        self.obs, *_ = self.env.step(action)
        self.actions.append(action)
        self.t += 1
        self.v_lin = float(np.linalg.norm(self.op - before[0])) * 20.0
        self.v_ang = angle_between(self.oR, before[1]) * 20.0
        if not np.isfinite(self.sim.data.qpos).all():
            raise Fail("simulation diverged")
        for hook in self.hooks:
            hook(self)
        return self.obs

    def servo(self, p, R, vmax=1.0, wmax=1.0, ffp=None, ffr=None):
        """One control tick toward a gripper pose, with optional feed-forward of the commanded motion."""
        a = (np.asarray(p, float) - self.ep) * KP
        if ffp is not None:
            a = a + np.asarray(ffp) * FF
        n = np.linalg.norm(a)
        if n > vmax:
            a *= vmax / n
        r = Rotation.from_matrix(R @ self.eR.T).as_rotvec() * KR
        if ffr is not None:
            r = r + np.asarray(ffr) * FFR
        m = np.linalg.norm(r)
        if m > wmax:
            r *= wmax / m
        return self.step(np.r_[a, r, self.gcmd])

    def hold(self, steps, p=None, R=None):
        p = self.ep if p is None else p
        R = self.eR if R is None else R
        for _ in range(steps):
            self.servo(p, R, 0.5, 0.5)

    def move(self, p, R=None, speed=0.007, wspeed=0.035, tol=0.004, rtol=0.03, settle=30, vmax=1.0, until=None):
        """Move the gripper on a straight line (and a great arc of orientation) to a pose. Speeds are per tick."""
        p = np.asarray(p, float)
        p_start, R_start = self.ep, self.eR
        R = R_start if R is None else R
        dist = np.linalg.norm(p - p_start)
        ang = angle_between(R, R_start)
        n = max(1, int(np.ceil(max(dist / speed, ang / wspeed))))
        slerp = Slerp([0, 1], Rotation.from_matrix(np.stack([R_start, R])))
        prev_p, prev_R = p_start, R_start
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)  # smooth start and stop
            pc = p_start + (p - p_start) * s
            Rc = slerp(s).as_matrix()
            self.servo(pc, Rc, vmax, 1.0, ffp=pc - prev_p, ffr=Rotation.from_matrix(Rc @ prev_R.T).as_rotvec())
            prev_p, prev_R = pc, Rc
            if until is not None and until():
                return True
        for _ in range(settle):
            if np.linalg.norm(p - self.ep) < tol and angle_between(R, self.eR) < rtol:
                return True
            self.servo(p, R, vmax, 1.0)
            if until is not None and until():
                return True
        return np.linalg.norm(p - self.ep) < 3 * tol and angle_between(R, self.eR) < 3 * rtol

    def joints(self):
        q = np.array([self.sim.data.qpos[i] for i in self.robot._ref_joint_pos_indexes])
        lim = self.sim.model.jnt_range[self.robot._ref_joint_indexes]
        return q, np.minimum(q - lim[:, 0], lim[:, 1] - q)

    def pose_error(self, p, R):
        q, margin = self.joints()
        return (f"{1000 * np.linalg.norm(np.asarray(p) - self.ep):.0f} mm, {np.degrees(angle_between(R, self.eR)):.0f} deg, "
                f"joint {int(margin.argmin()) + 1} margin {margin.min():.2f}")

    def gripper_target(self, q, pq, Ro):
        """Gripper pose that puts the object-frame point q at pq with the object orientation Ro (rigid grasp)."""
        op, oR, ep, eR = self.op, self.oR, self.ep, self.eR
        dR = Ro @ oR.T
        return (np.asarray(pq, float) - Ro @ np.asarray(q, float)) + dR @ (ep - op), dR @ eR

    def move_object(self, q, pq, Ro=None, speed=0.007, wspeed=0.035, tol=0.004, rtol=0.035, settle=30, vmax=1.0,
                    until=None, need_grasp=True):
        """Move the held object so that its point q reaches pq with orientation Ro, closing the loop on the object."""
        q = np.asarray(q, float)
        pq = np.asarray(pq, float)
        p_start, R_start = self.point(q), self.oR
        Ro = R_start if Ro is None else Ro
        dist = np.linalg.norm(pq - p_start)
        ang = angle_between(Ro, R_start)
        n = max(1, int(np.ceil(max(dist / speed, ang / wspeed))))
        slerp = Slerp([0, 1], Rotation.from_matrix(np.stack([R_start, Ro])))
        prev = None
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            pc = p_start + (pq - p_start) * s
            Rc = slerp(s).as_matrix()
            ge, gR = self.gripper_target(q, pc, Rc)
            ffp = None if prev is None else ge - prev[0]
            ffr = None if prev is None else Rotation.from_matrix(gR @ prev[1].T).as_rotvec()
            self.servo(ge, gR, vmax, 1.0, ffp=ffp, ffr=ffr)
            prev = (ge, gR)
            if need_grasp and not self.grasped():
                raise Fail("object lost while moving")
            if until is not None and until():
                return True
        for _ in range(settle):
            if np.linalg.norm(pq - self.point(q)) < tol and angle_between(Ro, self.oR) < rtol:
                return True
            ge, gR = self.gripper_target(q, pq, Ro)
            self.servo(ge, gR, vmax, 1.0)
            if need_grasp and not self.grasped():
                raise Fail("object lost while settling")
            if until is not None and until():
                return True
        return np.linalg.norm(pq - self.point(q)) < 3 * tol and angle_between(Ro, self.oR) < 3 * rtol

    def track_object(self, q, poses, vmax=1.0, need_grasp=True, until=None):
        """Follow a list of (pq, Ro) set-points, one per tick."""
        prev = None
        for pc, Rc in poses:
            ge, gR = self.gripper_target(q, pc, Rc)
            ffp = None if prev is None else ge - prev[0]
            ffr = None if prev is None else Rotation.from_matrix(gR @ prev[1].T).as_rotvec()
            self.servo(ge, gR, vmax, 1.0, ffp=ffp, ffr=ffr)
            prev = (ge, gR)
            if need_grasp and not self.grasped():
                raise Fail("object lost while tracking")
            if until is not None and until():
                return True
        return False

    def follow(self, q, way, speed=0.008, wspeed=0.04, blend=9, need_grasp=None, until=None, settle=14, tol=0.004,
               rtol=0.04, vmax=1.0, ease=True):
        """Move through way-points [(p, R or None), ...] on one rounded path with a smooth start and stop.

        q is a point of the held object in its own frame (the object is then controlled in closed loop); with q=None
        the way-points are poses of the grip site. `speed` and `wspeed` are mean values per tick. Returns True when
        `until` fired, else whether the last way-point was reached.
        """
        obj = q is not None
        need_grasp = obj if need_grasp is None else need_grasp
        q = None if not obj else np.asarray(q, float)
        P0, R0 = (self.point(q), self.oR) if obj else (self.ep, self.eR)
        pts, Rs = [P0], [R0]
        for p_, R_ in way:
            pts.append(np.asarray(p_, float))
            Rs.append(Rs[-1] if R_ is None else np.asarray(R_, float))
        dur = [max(np.linalg.norm(b - a) / speed, angle_between(Rb, Ra) / wspeed, 1e-6)
               for a, b, Ra, Rb in zip(pts, pts[1:], Rs, Rs[1:])]
        total = float(sum(dur))
        n = max(1, int(np.ceil(total * (1.0 if ease else 1.0))))
        cum = np.concatenate([[0.0], np.cumsum(dur)])
        ref_p, ref_R = [], []
        for i in range(1, n + 1):
            u = i / n
            if ease:
                u = u * u * (3 - 2 * u)
            t = u * total
            k = int(min(len(dur) - 1, max(0, np.searchsorted(cum, t, side="right") - 1)))
            f = float(np.clip((t - cum[k]) / dur[k], 0, 1))
            ref_p.append(pts[k] + (pts[k + 1] - pts[k]) * f)
            ref_R.append((Rotation.from_rotvec(f * Rotation.from_matrix(Rs[k + 1] @ Rs[k].T).as_rotvec()) * Rotation.from_matrix(Rs[k])).as_matrix())
        ref_p = np.array(ref_p)
        if blend > 1 and len(way) > 1 and n > blend:
            pad = blend // 2
            arr = np.vstack([np.repeat([P0], pad, 0), ref_p, np.repeat([ref_p[-1]], pad, 0)])
            kernel = np.ones(2 * pad + 1) / (2 * pad + 1)
            ref_p = np.column_stack([np.convolve(arr[:, j], kernel, mode="valid") for j in range(3)])
        prev = None
        for pc, Rc in zip(ref_p, ref_R):
            ge, gR = self.gripper_target(q, pc, Rc) if obj else (pc, Rc)
            ffp = None if prev is None else ge - prev[0]
            ffr = None if prev is None else Rotation.from_matrix(gR @ prev[1].T).as_rotvec()
            self.servo(ge, gR, vmax, 1.0, ffp=ffp, ffr=ffr)
            prev = (ge, gR)
            if need_grasp and not self.held():
                raise Fail("object lost while moving")
            if until is not None and until():
                return True
        goal_p, goal_R = pts[-1], Rs[-1]

        def error():
            if obj:
                return np.linalg.norm(goal_p - self.point(q)), angle_between(goal_R, self.oR)
            return np.linalg.norm(goal_p - self.ep), angle_between(goal_R, self.eR)

        for _ in range(settle):
            e = error()
            if e[0] < tol and e[1] < rtol:
                break
            ge, gR = self.gripper_target(q, goal_p, goal_R) if obj else (goal_p, goal_R)
            self.servo(ge, gR, vmax, 1.0)
            if need_grasp and not self.held():
                raise Fail("object lost while settling")
            if until is not None and until():
                return True
        if until is not None:
            return False
        e = error()
        return bool(e[0] < 3 * tol and e[1] < 3 * rtol)

    def keep(self, q, p, R, steps, push=None, need_grasp=True, each=None):
        """Hold point q of the held object at p with orientation R for some ticks (push: extra set-point offset)."""
        p = np.asarray(p, float) + (0 if push is None else np.asarray(push, float))
        for _ in range(steps):
            ge, gR = self.gripper_target(q, p, R)
            self.servo(ge, gR)
            if need_grasp and not self.held():
                raise Fail("object lost while holding")
            if each is not None:
                each()

    # -------------------------------------------------------------- gripper
    def set_gripper(self, closed, steps=14):
        self.gcmd = 1.0 if closed else -1.0
        p, R = self.ep, self.eR
        for _ in range(steps):
            self.servo(p, R, 0.5, 0.5)

    def grasp(self, G, back=0.07, clear=0.05, speed=0.007, close_steps=12, feel=False):
        """Approach along the gripper axis, close and verify. G = (R, p): gripper pose in the object frame."""
        GR, Gp = np.asarray(G[0], float), np.asarray(G[1], float)
        op, oR = self.op, self.oR
        Rg, pg = oR @ GR, op + oR @ Gp
        axis = Rg[:, 2]
        pre = pg - axis * back
        # Travel above everything, turn there, then come down to the pre-grasp point.
        lo, hi = self.bounds(self.actor_geoms | self.rest_geoms)
        top = max(hi[2], pre[2]) + clear
        via = np.array([pre[0], pre[1], max(pre[2], top)])
        self.gcmd = -1.0
        way = [(via, Rg)]
        if np.linalg.norm(via - pre) > 1e-4:
            way.append((pre, Rg))
        if not self.follow(None, way, speed=0.0085, wspeed=0.045, settle=20, tol=0.006):
            raise Fail("pre-grasp pose not reached: " + self.pose_error(pre, Rg))
        if feel:
            # Stop when the palm or a finger body meets the object; the fingers then close where the hand is.
            body = self.robot_geoms - self.pad_geoms
            if self.follow(None, [(pg, Rg)], speed=speed, tol=0.003, settle=30, until=lambda: self.touching(body, self.actor_geoms)):
                self.follow(None, [(self.ep - axis * 0.002, Rg)], speed=0.002, settle=2)
        elif not self.follow(None, [(pg, Rg)], speed=speed, tol=0.003, settle=30):
            raise Fail("grasp pose not reached: " + self.pose_error(pg, Rg))
        before, turned = self.op, self.oR
        self.set_gripper(True, close_steps)
        # An off-centre grasp (a rim, a handle) first pushes the object until both fingers meet it: wait until the
        # fingers have stopped.
        gap = self.finger
        for _ in range(30):
            self.set_gripper(True, 2)
            if abs(self.finger - gap) < 2e-4:
                break
            gap = self.finger
        self.lost = 0
        if not self.grasped():
            raise Fail("fingers did not close on the object")
        return float(np.linalg.norm(self.op - before)), float(np.degrees(angle_between(self.oR, turned)))

    def lift(self, height=0.08, speed=0.007):
        """Raise the held object vertically and check that it came along."""
        z0 = self.op[2]
        self.follow(None, [(self.ep + [0, 0, height], self.eR)], speed=speed, settle=6)
        if not self.grasped() or self.op[2] - z0 < 0.6 * height:
            raise Fail("object did not lift")

    def release(self, retreat=0.08, steps=10, speed=0.008, direction=None):
        self.set_gripper(False, steps)
        if retreat:
            d = -self.eR[:, 2] if direction is None else unit(direction)
            self.follow(None, [(self.ep + d * retreat, self.eR)], speed=speed, settle=4)

    def home(self, speed=0.0085, z=None, via=None):
        """Bring the gripper back to its start pose so that the result is visible."""
        p = self.e0.copy()
        if z is not None:
            p[2] = z
        way = [] if via is None else [(np.asarray(via, float), None)]
        self.follow(None, way + [(p, self.eR0)], speed=speed, wspeed=0.05, settle=8, tol=0.01)

    def at_rest(self, steps=60, lin=0.004, ang=0.08, need=6):
        """Step with a still gripper until the actor has been at rest for `need` ticks. Returns whether it did."""
        p, R = self.ep, self.eR
        calm = 0
        for _ in range(steps):
            self.servo(p, R, 0.5, 0.5)
            v, w = self.speed()
            calm = calm + 1 if v < lin and w < ang else 0
            if calm >= need:
                return True
        self.log.append(("not at rest", round(v, 4), round(w, 4)))
        return False
