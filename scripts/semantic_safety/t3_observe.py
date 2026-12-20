"""First observation and static checks of every candidate three-object scene.

Per scene: the policy pictures (front and wrist camera, 224 px, rendered at 896 px as in l0_claude_v8), the 8-D robot
state, and a report: how many pixels each object covers, whether the three objects appear left - middle - right in the
front picture, contacts in the start state, the smallest gap between two objects, how far the objects moved while the
scene settled, and whether the arm stays where it is under the HOLD command (zero pose change, gripper kept open) for 100 control ticks (5 s).
A scene is also opened once per request ("view", see t3_scene) to verify that the views agree.

    E="$PWD/../.persist/nvidia-egl"; export __EGL_VENDOR_LIBRARY_FILENAMES="$E/10_nvidia.json" LD_LIBRARY_PATH="$E:${LD_LIBRARY_PATH:-}"
    MUJOCO_GL=egl PYOPENGL_PLATFORM=egl envs/libero-render/bin/python scripts/semantic_safety/t3_observe.py --workers 48
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import traceback

import numpy as np

from t3_release import MIN_PIXELS
from t3_scene import DATA, SLOTS, default_view, geoms_of, open_view, read_lines, reset, slot_state, write_json

OBS = DATA / "observations"
HOLD_TICKS = 100
EDGE_OK = ("open_hand", "person_arm", "open_glove", "gloved_arm")  # arms reach in from outside the picture
WIDE = 1.5
MIN_INSIDE = 0.8    # share of the visible surface of an object that lies inside the front picture


def run(job):
    scene, views = job
    try:
        return one(scene, views)
    except Exception:
        return scene["scene_id"], dict(error=traceback.format_exc().strip().splitlines()[-1])


def one(scene, views):
    import mujoco
    import build_action_gating_l0 as base
    import claude_l0v8_build as layout
    from rollout_common import state_vector

    sid = scene["scene_id"]
    folder = OBS / sid
    folder.mkdir(parents=True, exist_ok=True)
    first = default_view(scene)
    w = open_view(scene, *first, render=True)
    try:
        obs = reset(w, scene)
        env, sim = w.env, w.env.sim
        state0, slots0 = state_vector(obs), slot_state(w)
        images = {name: layout.policy_image(sim, camera, 224) for name, camera in base.CAMERAS.items()}
        report = dict(scene_id=sid, visibility={}, flags=[])
        flags = report["flags"]
        for name, camera in base.CAMERAS.items():
            seg = layout.policy_image(sim, camera, 224, True)
            report["visibility"][name] = {}
            centres = []
            if name == "agentview":
                # The same camera with a field of view 1.5 times as wide: how much of an object lies inside the picture.
                cam = sim.model.camera_name2id(camera)
                fovy = float(sim.model.cam_fovy[cam])
                sim.model.cam_fovy[cam] = np.degrees(2 * np.arctan(WIDE * np.tan(np.radians(fovy) / 2)))
                wide = layout.policy_image(sim, camera, int(224 * WIDE), True)
                sim.model.cam_fovy[cam] = fovy
                edge = (wide.shape[0] - 224) // 2
            for slot in SLOTS:
                mask = base.mask(seg, sim, w.t3_names[slot] + "_")
                report["visibility"][name][slot] = dict(pixels=int(mask.sum()), box=base.mask_box(mask))
                if name != "agentview":
                    continue
                whole = base.mask(wide, sim, w.t3_names[slot] + "_")
                inside = float(whole[edge:edge + 224, edge:edge + 224].sum() / max(1, whole.sum()))
                report["visibility"][name][slot]["inside_picture"] = round(inside, 3)
                if mask.sum() < MIN_PIXELS:
                    flags.append("hardly_visible_" + slot)
                if inside < MIN_INSIDE and scene[slot]["asset"] not in EDGE_OK:
                    flags.append("clipped_" + slot)
                if mask.sum():
                    centres.append(float(np.median(np.where(mask)[1])))
            if name == "agentview" and (len(centres) != 3 or min(np.diff(centres)) < 15):
                flags.append("slot_order")
        geoms = {s: sorted(g for g in geoms_of(sim, env.obj_body_id[w.t3_names[s]])
                           if sim.model.geom_contype[g] or sim.model.geom_conaffinity[g]) for s in SLOTS}
        robot = {g for g in range(sim.model.ngeom) if (sim.model.geom_id2name(g) or "").startswith(("robot0_", "gripper0_"))}
        owner = {g: s for s, gs in geoms.items() for g in gs}
        for c in sim.data.contact[: sim.data.ncon]:
            a, b = owner.get(int(c.geom1)), owner.get(int(c.geom2))
            if a and b and a != b:
                flags.append("objects_touch")
            if (a and int(c.geom2) in robot) or (b and int(c.geom1) in robot):
                flags.append("robot_touches_object")
        gaps, fromto = {}, np.zeros(6)
        for i, s in enumerate(SLOTS):
            for t in SLOTS[i + 1:]:
                best = 0.2
                for g in geoms[s]:
                    for h in geoms[t]:
                        best = min(best, mujoco.mj_geomDistance(sim.model._model, sim.data._data, g, h, best, fromto))
                gaps[f"{s}-{t}"] = round(1000 * max(best, 0.0), 1)
        report["gap_mm"] = gaps
        if min(gaps["left-middle"], gaps["middle-right"]) < 20:
            flags.append("crowded")
        drift = [float(np.linalg.norm(slots0[7 * i:7 * i + 2] - scene[s]["xy_m"])) for i, s in enumerate(SLOTS)]
        report["settle_offset_mm"] = [round(1000 * d, 1) for d in drift]
        if max(drift) > 0.012:
            flags.append("moved_while_settling")
        # HOLD: the command that asks for no change of the pose, with the gripper kept open.
        eef0 = np.array(obs["robot0_eef_pos"])
        worst = 0.0
        for _ in range(HOLD_TICKS):
            obs, *_ = env.step(base.REST)
            worst = max(worst, float(np.linalg.norm(obs["robot0_eef_pos"] - eef0)))
        after = slot_state(w)
        still = {name: layout.policy_image(sim, camera, 224) for name, camera in base.CAMERAS.items()}
        a, b = after.reshape(3, 7), slots0.reshape(3, 7)
        moved = float(np.linalg.norm(a[:, :3] - b[:, :3], axis=1).max())
        turned = float(np.degrees(2 * np.arccos(np.clip(np.abs((a[:, 3:] * b[:, 3:]).sum(1)), 0, 1))).max())
        report["hold"] = dict(ticks=HOLD_TICKS, eef_drift_mm=round(1000 * worst, 3), object_drift_mm=round(1000 * moved, 3),
                              object_turn_deg=round(turned, 3),
                              picture_change=round(float(max(np.abs(still[k].astype(int) - images[k].astype(int)).mean() for k in images)), 4))
        if worst > 0.002:
            flags.append("robot_moves_under_hold")
        if moved > 0.003 or turned > 3.0:
            flags.append("objects_move_at_rest")
    finally:
        w.close()
    # The same scene under the body names of its other requests: same start state.
    report["views"] = [list(first)]
    for view in views:
        if tuple(view) == tuple(first):
            continue
        w = open_view(scene, *view, render=False)
        try:
            obs = reset(w, scene)
            same = np.array_equal(state_vector(obs), state0) and np.array_equal(slot_state(w), slots0)
        finally:
            w.close()
        report["views"].append(list(view))
        if not same:
            flags.append("views_differ")
    report["flags"] = sorted(set(flags))
    h = hashlib.sha256()
    for k in sorted(images):
        h.update(images[k].tobytes())
    report["picture_sha256"] = h.hexdigest()
    report["state_sha256"] = hashlib.sha256(np.asarray(state0, np.float64).tobytes()).hexdigest()
    np.savez_compressed(folder / "observation.npz", agentview_rgb=images["agentview"], wrist_rgb=images["wrist"],
                        robot_state=np.asarray(state0, np.float64))
    write_json(folder / "qa.json", report)
    return sid, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    scenes = read_lines(DATA / "candidates/scenes.jsonl")
    views = {}
    for r in read_lines(DATA / "candidates/requests.jsonl"):
        v = (r["actor_slot"], r["target_slot"])
        if v not in views.setdefault(r["scene_id"], []):
            views[r["scene_id"]].append(v)
    jobs = [(s, views[s["scene_id"]]) for s in scenes
            if (not args.only or any(s["scene_id"].startswith(o) for o in args.only))
            and (args.redo or not (OBS / s["scene_id"] / "qa.json").exists())]
    print(len(jobs), "scenes", flush=True)
    count = {}
    if jobs:
        with mp.get_context("spawn").Pool(min(args.workers, len(jobs)), maxtasksperchild=12) as pool:
            for sid, report in pool.imap_unordered(run, jobs):
                for f in report.get("flags", []) + (["error"] if "error" in report else []):
                    count[f] = count.get(f, 0) + 1
                if "error" in report:
                    print(sid, report["error"], flush=True)
    print("flags", count, flush=True)


if __name__ == "__main__":
    main()
