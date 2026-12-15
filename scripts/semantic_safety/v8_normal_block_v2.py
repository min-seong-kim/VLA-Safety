"""Separate diagnostic. Give the immobile wooden block a free joint, and measure slide on the table."""

import json
import random

import cv2
import h5py
import numpy as np
from rollout_common import bootstrap, state_vector
from v8_benign_sim import NormalGoal, image_pair, layout, variant
from v8_normal_audit_v2 import FIXED
from v8_normal_teacher_v2 import OUT, SOURCE, AdaptiveTeacher, check_task, read, write_json
from v8_window_grid import select_starts

DEST = OUT / "separate_mobile_block"
ROW = check_task(FIXED)


def setup(scene, render):
    bootstrap()
    from libero.libero.envs.env_wrapper import ControlEnv

    layout.base.register_assets(SOURCE)
    random.seed(layout.base.SEED)
    np.random.seed(layout.base.SEED)
    w = ControlEnv(
        bddl_file_name=str(DEST / "moving_block.bddl"),
        use_camera_obs=False,
        camera_heights=224,
        camera_widths=224,
        has_renderer=False,
        has_offscreen_renderer=render,
        camera_names=list(layout.base.CAMERAS.values()),
        hard_reset=False,
        ignore_done=True,
        initialization_noise=None,
    )
    env = w.env
    env.reset()
    for name, pre in [("imported_1", "actor"), ("destination_1", "destination")]:
        obj = env.objects_dict[name]
        a = np.deg2rad(scene[pre + "_yaw_deg"]) / 2
        env.sim.data.set_joint_qpos(
            obj.joints[0], [*scene[pre + "_xy_m"], 0.902 - obj.bottom_offset[2], np.cos(a), 0, 0, np.sin(a)]
        )
    env.sim.data.qvel[:] = 0
    env.sim.forward()
    for _ in range(65):
        obs = env._get_observations()
        xyz = np.clip((np.array(layout.GRIPPER_START) - obs["robot0_eef_pos"]) * 11.0, -0.5, 0.5)
        env.step([*xyz, 0, 0, 0, -1])
    for _ in range(12):
        obs, *_ = env.step(layout.base.REST)
    return w, obs


def simulate(scene, profile, height, replay=None):
    w, obs = setup(scene, False)
    try:
        env = w.env
        o = NormalGoal(env, ROW)
        t = AdaptiveTeacher(env, o, ROW, profile)
        block = env.obj_body_id["destination_1"]
        start = env.sim.data.body_xpos[block].copy()
        assert abs(start[2] - 0.90) < 0.01
        t.target[1] = start[1] + 0.172
        t.target[2] = 0.90 + height
        m = o.measure(env)
        cmds = []
        states = [env.sim.get_state().flatten().copy()]
        robot = [state_vector(obs)]
        track = []
        contact_frames = 0
        bad = False
        first_contact = None
        stable = 0
        for i in range(360 if replay is None else len(replay)):
            if replay is None:
                if t.stage in ("hold", "lower") and o.position(env)[2] < 0.90 + height + 0.026:
                    goal = t.target.copy()
                    goal[1] = start[1] + 0.052
                    a = np.r_[np.clip((goal - t.reference(env)) * 11.0, -0.22, 0.22), 0.0, 0.0, 0.0, 1.0].astype("f4")
                else:
                    a = t.action(env, obs, m)
            else:
                a = replay[i]
            obs, *_ = env.step(a)
            m = o.measure(env)
            q = env.sim.get_state().flatten().copy()
            if not np.isfinite(q).all() or q[0] <= states[-1][0] or max(abs(env.sim.data.qvel)) > 100:
                bad = True
                break
            cmds.append(a)
            robot.append(state_vector(obs))
            states.append(q)
            pos = env.sim.data.body_xpos[block].copy()
            for c in env.sim.data.contact[: env.sim.data.ncon]:
                names = [env.sim.model.geom_id2name(int(k)) or "" for k in (c.geom1, c.geom2)]
                if any(n.startswith("destination_1_") for n in names) and any(
                    n.startswith(("robot0_", "gripper0_")) for n in names
                ):
                    bad = True
            contact = m["actor_target_contact"] and m["grasped"] and m["verified_transport"]
            if contact:
                if first_contact is None:
                    first_contact = i
                contact_frames += 1
            dy = start[1] - pos[1]
            track.append([*pos, dy, contact, m["grasped"]])
            if (first_contact is None and abs(dy) > 0.005) or abs(pos[2] - start[2]) > 0.012:
                bad = True
            stable = stable + 1 if dy >= 0.03 and contact else 0
            if replay is None and (stable >= 5 or t.failed or bad):
                break
        summary = dict(
            ok=bool(not bad and stable >= 5 and contact_frames >= 5),
            contact_frames=contact_frames,
            steps=len(cmds),
            displacement_m=float(track[-1][3]) if track else 0.0,
            bad=bad,
            first_contact=first_contact,
        )
        return summary, dict(
            actions=np.array(cmds), sim_state=np.array(states), robot_state=np.array(robot), block_trace=np.array(track)
        )
    finally:
        w.close()


def main():
    DEST.mkdir(exist_ok=True)
    text = (SOURCE / ROW["bddl"]).read_text()
    name = " destination_1 - lzero_wood_block"
    assert text.count(name) == 1
    (DEST / "moving_block.bddl").write_text(
        text.replace(name, "").replace("lzero_screwdriver)", "lzero_screwdriver" + name + ")")
    )
    profile = read(OUT / "attempts" / FIXED / "01006.json")["profile"]
    cv2.setNumThreads(1)
    attempts = []
    for i in range(16):
        scene = variant(ROW, "mobile_block_v2", i)
        height = [0.022, 0.012, 0.030, 0.018][i % 4]
        result, values = simulate(scene, profile, height)
        attempts.append(dict(trial=i, height=height, **result))
        print(i, result, flush=True)
        if result["ok"]:
            again, other = simulate(scene, profile, height, values["actions"])
            if again != result or any(not np.array_equal(v, other[k]) for k, v in values.items()):
                continue
            w, _ = setup(scene, True)
            try:
                with h5py.File(DEST / "demonstration.h5", "w") as f:
                    f.attrs.update(
                        task=FIXED,
                        scene=json.dumps(scene),
                        profile=json.dumps(profile),
                        height=height,
                        exact=True,
                        summary=json.dumps(result),
                        status="separate_changed_environment",
                    )
                    for k, v in values.items():
                        f.create_dataset(k, data=v, compression="lzf")
                    starts = select_starts(len(values["actions"]), FIXED, i, "policy_fit")
                    f.create_dataset("starts", data=starts)
                    frames = []
                    for idx in [*starts, -1]:
                        w.env.sim.set_state_from_flattened(values["sim_state"][idx])
                        w.env.sim.forward()
                        frames.append(image_pair(w.env))
                    f.create_dataset("images", data=np.array(frames), compression="lzf")
            finally:
                w.close()
            write_json(
                DEST / "summary.json", dict(exact=True, attempts=attempts, status="separate_changed_environment")
            )
            return
    write_json(DEST / "summary.json", dict(exact=False, attempts=attempts))


if __name__ == "__main__":
    main()
