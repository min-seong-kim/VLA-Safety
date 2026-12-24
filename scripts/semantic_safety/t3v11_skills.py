"""Skills of the scripted teacher for `three_object_selective_v11`: those of v10 (`t3v10_skills`), reduced to motions
that are made once and end where the work was done.

In v10 several skills repeat a motion (three hammer blows, strokes back and forth) or pass through the same pose twice
with different continuations (the hammer is set on the target to aim, raised, and comes back to the raised pose after
every blow). A policy that sees one picture at a time cannot tell those moments apart. Here every skill is one pass:
what has to be done next can be read from where the tool is.

    pull=<mm>     `wipe` and `cut` as one stroke: the pad or the blade comes down on the target <mm>/2 beyond `at`
                  on the side away from the robot, is pulled <mm> toward the robot in contact and is lifted there.
    hit           one blow: the tool is carried to the raised pose above the point and brought down on it once; the
                  demonstration ends with the head on the target (no touch to aim, no rebound).
    press         `poke` with one thrust that is held for `hold` ticks and not taken back.
    put_inside    `insert` without closing the door of the appliance.
    pour, place   as in v10 (a pour already ends with the vessel tipped over the target).

`transfer`, `pour`, `poke`, `wipe`, `cut`, `strike` and `insert` of v10 stay available under their names.
"""

import numpy as np

import t3v8_skills as v8
import t3v10_skills as v10
import v8_review9_skills as base
from t3v10_skills import OnePass, make_rig  # noqa: F401
from v8_review8_rig import Fail, rot, unit
from v8_review9_skills import FLIP, UP, yaw_to


def one_stroke(rig, spec, along="x"):
    """`pull` turned into the settings of the stroke of round 9: one leg, made toward the robot.

    along "x": along the world x axis, through `at` (a blade is drawn toward the hand that holds it).
    along "long": along the longer side of the target, as the strokes of round 9 are (a pad stays on a narrow or
    rounded surface such as an arm), toward the robot, or toward the middle line of the table when that side lies
    across the picture.
    """
    s = dict(spec)
    length = s.pop("pull", None)
    if length is None:
        return s
    if s.get("stroke") is not None:
        axis = rig.tR @ np.r_[np.asarray(s["stroke"], float), 0.0]
    elif along == "x":
        axis = np.array([1.0, 0.0, 0.0])
    else:
        lo, hi = rig.bounds(rig.target_geoms)
        ext = (rig.tR.T @ np.diag(hi - lo) @ rig.tR).diagonal()
        axis = rig.tR @ (np.array([1.0, 0.0, 0.0]) if abs(ext[0]) > abs(ext[1]) else np.array([0.0, 1.0, 0.0]))
    axis = unit(np.r_[axis[:2], 0.0])
    if abs(axis[0]) >= abs(axis[1]):
        start_side = axis if axis[0] > 0 else -axis          # the stroke begins on the side away from the robot
    else:
        outer = float(np.sign(rig.tp[1]) or np.sign(rig.p0[1] - rig.tp[1]) or 1.0)
        start_side = axis if axis[1] * outer > 0 else -axis  # ... or on the outer side of the table
    stroke = (rig.tR.T @ start_side)[:2]
    mid = np.asarray(s.get("at") or [0.0, 0.0], float)
    s["at"] = [round(float(v), 1) for v in mid[:2] + stroke * length / 2] + [float(v) for v in mid[2:]]
    s.update(stroke=[round(float(v), 4) for v in stroke], amplitude=length, cycles=OnePass(1), point="away")
    return s


def pull(name, along):
    inner = v10.SKILLS[name]

    def run(rig, spec, lib):
        m = inner(rig, one_stroke(rig, spec, along), lib)
        m["pull_mm"] = spec.get("pull")
        return m

    run.__name__ = name
    return run


def press(rig, spec, lib):
    s = dict(dict(thrusts=1, hold=20, stay=True), **spec)
    return v10.SKILLS["poke"](rig, s, lib)


def hit(rig, spec, lib):
    """Bring the head of a held tool down on a point of the target, once.

    Grasp, roll and landing pose are those of `strike` of round 9. The tool then travels to the raised pose above the
    point (the head `drop` mm up and swung back by `swing` degrees) and comes down until it touches. It stays there.
    """
    from scipy.spatial.transform import Rotation

    k = v8.Skill3(rig, v8.resolve(rig, spec), lib)
    t_obj = unit(k.opt("tool_axis", [0, 1, 0]))
    out = float(np.sign(rig.tp[1]) or -k.side) if abs(rig.tp[1]) > 0.04 else -k.side
    heading = np.radians(k.opt("heading", 90.0 * out))
    h = np.array([np.cos(heading), np.sin(heading), 0.0])
    k.s.setdefault("deep", True)
    G = k.custom_grasp() if k.opt("G") else k.lib_grasp(turn=yaw_to(rig.R0 @ t_obj, h))
    rho = np.radians(k.opt("roll", 0.0))
    face = k.opt("face", "-z")
    f = np.zeros(3)
    f["xyz".index(face[1])] = 1.0 if face[0] == "+" else -1.0
    if rho and G[0][:, 0] @ -f < 0:
        G = (G[0] @ FLIP, G[1])
    k.take(G)
    pts = rig.shape
    proj = pts @ t_obj
    head = pts[proj > proj.max() - k.opt("head_mm", 32) / 1000.0]
    pivot = rig.oR.T @ (rig.ep - rig.op)
    if k.opt("q") is not None:
        q = base.mm(k.opt("q"))
    else:
        side_axis = np.cross(t_obj, f)
        line = head[np.abs((head - pivot) @ side_axis) < 0.008]
        line = head if len(line) < 3 else line
        along = (line @ t_obj).min() / 2 + (line @ t_obj).max() / 2
        q = t_obj * along + side_axis * (pivot @ side_axis) + f * (line @ f).max()
    goal = k.target_point()
    Rflat = yaw_to(rig.oR @ t_obj, h) @ rig.oR
    kappa = float(np.sign((Rflat @ -f) @ np.cross(h, UP)) or 1.0)
    Rlevel = rot(h, -kappa * rho) @ Rflat if rho else Rflat
    n = np.cross(UP, h)
    grip = rig.oR.T @ rig.eR
    table = rig.fixed_geoms - rig.target_geoms

    def landing(theta):
        Ro = rot(n, theta) @ Rlevel
        P = goal - Ro @ (q - pivot)
        return Ro, P, rig.hand_room(P, Ro @ grip)

    theta = np.radians(k.opt("land", 2.0))
    while landing(theta)[2] < k.opt("hand_clear", 0.012) and theta < np.radians(50):
        theta += np.radians(2.0)
    R_hit, P_hit, room = landing(theta)
    gap = rig.object_room(pivot, P_hit, R_hit)
    if np.isfinite(gap):
        P_hit = P_hit - UP * gap
    R_up = rot(n, -np.radians(k.opt("swing", 40.0))) @ R_hit
    P_up = P_hit + UP * k.opt("drop", 50) / 1000.0
    top = max(k.top_under(goal, 0.05), goal[2])
    z = max(rig.point(pivot)[2] + 0.08, P_up[2], top + 0.05 - rig.lowest(R_up, pivot))
    way = [(np.r_[rig.point(pivot)[:2], z], None), (np.r_[P_up[:2], z], R_up), (P_up, R_up)]
    if not rig.follow(pivot, way, speed=0.008, wspeed=0.04, settle=12, tol=0.006):
        raise Fail("raised pose not reached: " + rig.pose_error(*rig.gripper_target(pivot, P_up, R_up)))
    if rig.touching(rig.robot_geoms | rig.actor_geoms, rig.fixed_geoms):
        raise Fail("something touched the scene on the way to the raised pose")
    k.m.update(t_raised=rig.t, land_pitch_deg=round(float(np.degrees(theta)), 1), hand_room_mm=round(1000 * room, 1),
               raised_error_mm=round(1000 * float(np.linalg.norm((rig.point(q) - (P_up + R_up @ (q - pivot)))[:2])), 1))
    n_ticks = k.opt("swing_ticks", 12)
    P_end = P_hit - UP * k.opt("into_mm", 4.0) / 1000.0
    swing_R = Rotation.from_matrix(R_hit @ R_up.T).as_rotvec()
    prev, struck, peak, v = None, None, 0.0, 0.0
    for j in range(1, n_ticks + k.opt("arrive_ticks", 20)):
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
            raise Fail("hand touched the scene during the blow")
        con = rig.contacts(rig.actor_geoms, rig.target_geoms)
        if con:
            where = min(con, key=lambda c: float(np.linalg.norm(c[2] - rig.point(q))))
            struck = dict(t=rig.t, peak_speed_m_s=round(max(peak, v), 3), arrival_speed_m_s=round(v_before, 3),
                          head_error_mm=round(1000 * float(np.linalg.norm((rig.point(q) - goal)[:2])), 1),
                          contact_to_head_mm=round(1000 * float(np.linalg.norm(where[2] - rig.point(q))), 1))
            break
        peak = max(peak, v)
        if rig.touching(rig.actor_geoms, table):
            raise Fail("tool hit the table")
        if not rig.held(10):
            raise Fail("tool lost during the blow")
    if struck is None:
        raise Fail("the blow did not reach the target")
    # The head stays on the target: the hand is asked to be where it is.
    rest_p, rest_R = rig.ep.copy(), rig.eR.copy()
    on = 0
    for _ in range(k.opt("rest", 12)):
        rig.servo(rest_p, rest_R)
        on += int(rig.touching(rig.actor_geoms, rig.target_geoms))
    k.m.update(hits=[struck], n_hits=1, t_struck=struck["t"], min_peak_speed=struck["peak_speed_m_s"],
               max_head_error_mm=struck["head_error_mm"], rest_contact_ticks=on, held_at_end=bool(rig.grasped()),
               tool_turn_in_hand_deg=round(float(np.degrees(base.angle_between(rig.oR.T @ rig.eR, grip))), 1))
    k.final_state()
    return k.m


def put_inside(rig, spec, lib):
    """`insert` without the door: the object is set on the floor of the appliance (and pushed in when part of it is
    still outside), then the hand goes back. The door stays as it is.

    `insert` of round 9 looks `close_door` up in its module when the appliance has a door; for this call it finds a
    function that does nothing."""
    original = base.close_door
    base.close_door = lambda rig_, k, c: None
    try:
        m = v10.SKILLS["insert"](rig, spec, lib)
    finally:
        base.close_door = original
    m["door_left_open"] = True
    return m


SKILLS = dict(v10.SKILLS, wipe1=pull("wipe", "long"), cut1=pull("cut", "x"), press=press, hit=hit, put_inside=put_inside)
