"""Conservative static horizontal clearance to a door sweeping about a vertical axis."""

import itertools
import math
import numpy as np
from t3v6_assets import OUT, DATA, DRAFT, read, write


def bounds(m, d, i):
    """World XY bounds. Use transformed mesh vertices or analytic primitive supports."""
    import mujoco as mj

    typ = mj.mjtGeom
    k = m.geom_type[i]
    ctr = d.geom_xpos[i, :2]
    rot = d.geom_xmat[i].reshape(3, 3)[:2, :]
    size = m.geom_size[i]
    if k == typ.mjGEOM_MESH:
        j = m.geom_dataid[i]
        off = m.mesh_vertadr[j]
        pts = m.mesh_vert[off : off + m.mesh_vertnum[j]] @ rot.T + ctr
        return pts.min(0), pts.max(0)
    if k == typ.mjGEOM_BOX:
        span = np.abs(rot) @ size
    elif k == typ.mjGEOM_ELLIPSOID:
        span = np.linalg.norm(rot * size, axis=1)
    elif k == typ.mjGEOM_CAPSULE:
        span = size[0] + np.abs(rot[:, 2]) * size[1]
    elif k == typ.mjGEOM_CYLINDER:
        span = size[0] * np.linalg.norm(rot[:, :2], axis=1) + np.abs(rot[:, 2]) * size[1]
    elif k == typ.mjGEOM_SPHERE:
        span = np.full(2, size[0])
    else:
        raise ValueError(k)
    return ctr - span, ctr + span


def envelope(scene, view_dir=None):
    import t3_scene

    name = scene["scene_id"]
    a, t = scene["view_slots"][0]
    w = t3_scene.open_view(scene, a, t, render=False, folder=view_dir or OUT / "draft/door_views")
    try:
        t3_scene.reset(w, scene)
        sim = w.env.sim
        m, d = sim.model._model, sim.data._data
        prefix = w.t3_names["left"]
        door = w.env.fixtures_dict[prefix].joints[0]
        pivot = sim.model.body_name2id(prefix + "_microdoorroot")

        def contact(b):
            return [i for i in t3_scene.geoms_of(sim, b) if m.geom_contype[i] or m.geom_conaffinity[i]]

        moving = contact(pivot)
        assert len(moving) >= 3
        others = {pos: contact(w.env.obj_body_id[w.t3_names[pos]]) for pos in ["middle", "right"]}
        q0 = sim.data.get_joint_qpos(door)
        assert abs(q0 + 1.79) < 0.002
        sim.data.set_joint_qpos(door, 0.0)
        sim.forward()
        joint = m.joint(door).id
        centre = d.xanchor[joint, :2]
        assert np.linalg.norm(d.xaxis[joint, :2]) < 1e-6
        # A disk containing the door, its handle and a margin also contains every intermediate angle.
        radius = max(np.linalg.norm(np.max(np.abs(np.array(bounds(m, d, i)) - centre), axis=0)) for i in moving) + 0.002
        report = {
            "scene_id": name,
            "initial_angle": float(q0),
            "hinge_xy_m": centre.tolist(),
            "radius_mm": round(1000 * radius, 3),
        }
        clearance = {}
        for k, g in others.items():
            best = 1.0
            for i in g:
                lo, hi = bounds(m, d, i)
                dist = np.linalg.norm(centre - np.clip(centre, lo, hi))
                best = min(best, dist - radius)
            clearance[k] = math.floor(1000 * best * 100) / 100
        report["clearance_mm"] = clearance
        report["min_mm"] = min(clearance.values())
        return report
    finally:
        w.close()


def calculate(s):
    import json
    from t3v6_render import folder

    path = folder(s) / "hinge_v2.json"
    if not path.exists():
        q = envelope(s)
        path.parent.mkdir(exist_ok=True, parents=True)
        write(path, q)
    return json.loads(path.read_text())


def run(scenes, pool=None):
    cases = [s for s in scenes if s["left"]["asset"] == "microwave"]
    return list((pool.map if pool else map)(calculate, cases))


if __name__ == "__main__":
    import sys
    from multiprocessing import get_context

    with get_context("spawn").Pool(6) as pool:
        records = run(read(DRAFT / ("adjusted.jsonl" if "--final" in sys.argv else "design.jsonl")), pool)
    assert len(records) == 19
    for r in records:
        print(r["scene_id"], r["clearance_mm"])
    write(DATA / "qa/microwave_clearance.json", records)
