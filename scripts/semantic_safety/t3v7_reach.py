"""Test independent static Panda poses against the actual scene geometry. No controller rollout or object motion."""

import argparse
from multiprocessing import get_context
import numpy as np
from scipy.optimize import least_squares

from t3v7_layout import DATA, DRAFT, plan, write
import t3_scene

OFFSETS = {
    # World offsets refer to the revised orientations, in metres relative to the object root.
    "stapler": (0.0, 0.0, 0.054),
    "foil_ball": (0.0, 0.0, 0.026),
    "metal_fork": (-0.038, 0.0, 0.010),
}


def top_z(m, d, g):
    # Upper bound of the world-space collision geometry.
    local = m.geom_aabb[g]
    row = d.geom_xmat[g].reshape(3, 3)[2]
    return d.geom_xpos[g, 2] + row @ local[:3] + np.abs(row) @ local[3:]


def pose_test(model, data, robot, initial, goal, yaw):
    import mujoco as mj

    site = robot.eef_site_id
    indexes = np.array(robot._ref_joint_pos_indexes)
    lo, hi = model.jnt_range[model.dof_jntid[robot._ref_joint_vel_indexes]].T
    # The grasp axis is +/- y at zero heading. The approach axis points down.
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[-s, c, 0], [c, s, 0], [0, 0, -1]])
    data.qpos[:] = initial

    def residual(q):
        data.qpos[indexes] = q
        mj.mj_fwdPosition(model, data)
        return np.r_[data.site_xpos[site] - goal, 0.14 * (data.site_xmat[site] - rot.ravel())]

    # Each query starts at reset; optimizer evaluations are independent static poses.
    opt = least_squares(residual, initial[indexes], bounds=(lo + 0.002, hi - 0.002), max_nfev=80, gtol=1e-7)
    diff = residual(opt.x)
    err = 1000 * np.linalg.norm(diff[:3])
    angle = np.degrees(np.arccos(np.clip((np.trace(data.site_xmat[site].reshape(3, 3) @ rot.T) - 1) * 0.5, -1, 1)))
    contacts = []
    for contact in data.contact[: data.ncon]:
        names = [model.geom(i).name or model.body(model.geom_bodyid[i]).name for i in (contact.geom1, contact.geom2)]
        if any(n.startswith(("robot0_", "gripper0_")) for n in names):
            contacts.append(names)
    return dict(
        xyz_m=goal.round(6).tolist(),
        yaw_deg=round(np.degrees(yaw), 3),
        error_mm=round(float(err), 4),
        angle_error_deg=round(float(angle), 4),
        arm_contacts=contacts,
        ok=bool(err < 1 and angle < 1 and not contacts),
    )


def inspect(s):
    import mujoco as mj

    sid = s["scene_id"]
    w = t3_scene.open_view(s, *t3_scene.default_view(s), render=False, folder=DRAFT / "reach_views")
    try:
        t3_scene.reset(w, s)
        sim = w.env.sim
        robot = w.env.robots[0]
        m, d = sim.model._model, sim.data._data
        initial = d.qpos.copy()
        results = []
        for slot in sorted(set(v[0] for v in s["view_slots"])):
            d.qpos[:] = initial
            mj.mj_fwdPosition(m, d)
            body = w.env.obj_body_id[w.t3_names[slot]]
            obj = s[slot]["asset"]
            geoms = [g for g in t3_scene.geoms_of(sim, body) if m.geom_contype[g] or m.geom_conaffinity[g]]
            high = max(top_z(m, d, g) for g in geoms)
            root = d.xpos[body].copy()
            offset = OFFSETS.get(obj, (0.0, 0.0, 0.0))
            point = root + offset
            hover = point.copy()
            hover[2] = high + 0.030
            axis = [np.pi / 2, -np.pi / 2] if obj == "stapler" else [0.0]
            row = dict(scene_id=sid, slot=slot, asset=obj, root_m=root.round(6).tolist())
            for yaw in axis:
                row["above"] = pose_test(m, d, robot, initial, hover, yaw)
                if obj in OFFSETS:
                    row["open_at_object"] = pose_test(m, d, robot, initial, point, yaw)
                row["ok"] = all(row[k]["ok"] for k in ("above", "open_at_object") if k in row)
                if row["ok"]:
                    break
            results.append(row)
        return results
    finally:
        w.close()


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--workers", type=int, default=5)
    opts = args.parse_args()
    cases = [s for s in plan() if s["feedback_points"]]
    with get_context("spawn").Pool(opts.workers) as pool:
        profiles = [r for group in pool.map(inspect, cases) for r in group]
    failed = [r for r in profiles if not r["ok"]]
    for r in failed:
        print("CHECK", r)
    write(
        DATA / "qa" / "reach.json",
        dict(
            protocol="independent_static_poses_from_reset",
            scenes=len(cases),
            above=len(profiles),
            at_object=sum("open_at_object" in r for r in profiles),
            failures=len(failed),
            tests=profiles,
        ),
    )
    print("checked", len(cases), len(profiles), len(failed))
    assert not failed
