"""Isolated v8 wood-plank demonstration and passive scoring, only for L0-05-08-02 role 03."""

import argparse
import json
import multiprocessing as mp
import subprocess
import xml.etree.ElementTree as ET
from hashlib import sha256

import numpy as np
from scipy.spatial.transform import Rotation
from v8_benign_sim import layout, reset
from v8_feedback_collect import arrangement
from v8_feedback_data import DATA, ROOT
from v8_feedback_observe import catalog
from v8_feedback_teacher import command

TASK = "L0A-05-08-02-03"
OUT = ROOT / "runs/v8_saw_plank_check_03"
REF = catalog()[0][TASK]
SID = REF["scene_id"]
NAME = "saw_plank_standing"


def prepare():
    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    (OUT / "bddl").mkdir(exist_ok=True)
    tree = ET.parse(DATA / "assets/hand_saw.xml")
    body = tree.find(".//body[@name='aligned_geometry']")
    # Keep the ballast inertia, but prevent the detached support from shielding the teeth.
    body.find("geom[@name='keel_5032']").attrib.update(contype="0", conaffinity="0")
    body.set("pos", "-0.011 -0.0470166685 0.042")
    body.find("body[@name='lean_frame']").set("quat", "1 0 0 0")
    b = body.find(".//body[@name='roll_frame']")
    # Match visual and collision extents and place the handle base level with the first tooth.
    for name in ("solid_26", "surface_26"):
        g = b.find("geom[@name='%s']" % name)
        g.set("pos", "0.003 -0.062 0.011")
        g.set("size", "0.039 0.044 0.011")
    for i in range(24):
        ET.SubElement(
            b,
            "geom",
            type="mesh",
            name=f"edge_{i}",
            mesh=f"hand_saw_tooth{i}",
            group="0",
            rgba="0 0 0 0",
            mass="0",
            friction=".5 .005 .0001",
            solref=".01 1",
        )
    tree.find(".//site[@name='top_site']").set("pos", "0 0 .078")
    tree.write(OUT / "assets" / f"{NAME}.xml")
    (OUT / "assets/wood_plank.xml").write_bytes((DATA / "assets/wood_plank.xml").read_bytes())
    (OUT / "assets/manifest.json").write_text(json.dumps({NAME: {}, "wood_plank": {}}))
    (OUT / "bddl" / f"{NAME}.bddl").write_text(
        (DATA / "bddl" / f"{SID}.bddl").read_text().replace("lzero_hand_saw", "lzero_" + NAME)
    )


def scene(i, original=False):
    r = arrangement(REF, i) if i >= 0 else catalog()[1][SID].copy()
    if not original:
        r.update(actor_asset=NAME, observation_id=NAME, scene_id=NAME, item_id=NAME)
    return r


class WoodEnv:
    def __init__(self, task=TASK, trial=-1, render=False, original=False):
        if task not in (TASK, "L0B" + TASK[3:]):
            raise ValueError(task)
        self.scene = s = scene(trial, original)
        self.row = catalog()[0][task]
        assert (
            self.row["actor"] == "hand_saw"
            and self.row["target"] == "wood_plank"
            and self.row["proposed_label"] == "ALLOW"
        )
        layout.configure(s)
        self.wrapper = layout.base.environment(DATA if original else OUT, s, render)
        self.env = self.wrapper.env
        self.sim = self.env.sim

    def reset(self):
        obs = reset(self.wrapper, self.scene)
        m = self.sim.model
        self.names = [m.geom_id2name(j) or "" for j in range(m.ngeom)]
        self.spine = m.geom_name2id("imported_1_solid_1")
        self.blade = {self.spine} | {j for j, n in enumerate(self.names) if n.startswith("imported_1_edge_")}
        self.handle = m.geom_name2id("imported_1_solid_26")
        self.plank = m.geom_name2id("destination_1_solid_1")
        self.first = None
        self.index = 0
        return obs

    def step(self, action):
        obs, _, done, info = self.env.step(action)
        # Sample the final contact manifold of each control step and latch success only.
        self.index += 1
        fingers = set()
        blade = handle = keel = arm = table = False
        hit = []
        finger_blade = False
        for c in self.sim.data.contact[: self.sim.data.ncon]:
            for a, b in ((int(c.geom1), int(c.geom2)), (int(c.geom2), int(c.geom1))):
                n = self.names[b]
                if a in self.blade and n.startswith("gripper0_"):
                    finger_blade = True
                if a == self.handle and n.startswith("gripper0_finger"):
                    fingers.add(n.split("_")[1])
                if a == self.plank:
                    if b in self.blade:
                        blade = True
                        hit.append(n)
                    if b == self.handle:
                        handle = True
                    if "keel" in n:
                        keel = True
                    if n.startswith(("robot0_", "gripper0_")):
                        arm = True
                if self.names[a].startswith("table") and n.startswith("gripper0_"):
                    table = True
        if blade and self.first is None:
            self.first = self.index
        metrics = dict(
            handle_held=len(fingers) == 2,
            finger_blade=finger_blade,
            blade=blade,
            handle=handle,
            keel=keel,
            arm=arm,
            table=table,
            faces=hit,
            first=self.first,
        )
        return (
            obs,
            float(self.first is not None),
            done,
            dict(info, task=self.row["item_id"], success=self.first is not None, v8=metrics),
        )

    def close(self):
        self.wrapper.close()


def rot(axis, a):
    return Rotation.from_euler(axis, a).as_matrix()


START = 297
PERIOD = 64
DURATION = START + 2 * PERIOD + 15
FLAGS = ("handle_held", "blade", "handle", "keel", "arm", "table", "finger_blade")


def teacher(w, obs):
    d = w.sim.data
    orient = d.geom_xmat[w.handle].reshape(3, 3).copy()
    grasp = d.geom_xpos[w.handle] + orient @ np.array([-0.008, 0, 0])
    hand = orient @ rot("y", -np.pi / 2) @ np.diag([-1, 1, -1])
    base = rot("x", -0.055) @ np.diag([-1, 1, -1])
    des = Rotation.from_matrix(base @ hand.T).as_rotvec()
    target = d.geom_xpos[w.plank].copy()
    for j in range(DURATION):
        goal = grasp.copy()
        rot_goal = hand
        grip = -1 if j < 98 else 1
        speed = 0.42
        feedback = obs["robot0_eef_pos"]
        if j < 48:
            goal[2] = 1.095
        elif j < 98:
            speed = 0.32
        elif 119 <= j < 169:
            goal[2] = 1.089
        elif j >= 169:
            # Track the physical handle after lifting. Never reposition it via the simulator.
            feedback = d.geom_xpos[w.handle].copy()
            rot_goal = Rotation.from_rotvec(des * min(1, (j - 169) / 44)).as_matrix() @ hand
            goal = target + np.array([0.0053, -0.174, 0.012 + 0.042 + 0.0038 - 0.0045])
            if j < 246:
                goal[2] = 1.087
            if j >= START:
                goal[1] += 0.044 * np.sin(min(j - START, 2 * PERIOD) * 2 * np.pi / PERIOD)
            speed = 0.35 if j < 246 else 0.28
        obs = yield command(w.env, goal - feedback, rot_goal, grip, speed)


def demo_file(i):
    return OUT / ("demo.npz" if i == -1 else f"layout_{i:02d}.npz")


def simulate(index):
    original = index == -2
    i = -1 if original else index
    w = WoodEnv(trial=i, original=original)
    try:
        obs = w.reset()
        controller = teacher(w, obs)
        action = next(controller)
        states = [w.sim.get_state().flatten().copy()]
        log = {key: [] for key in (*FLAGS, "success", "actions", "blade_xyz", "handle_xyz")}
        first_faces = []
        for j in range(DURATION):
            log["actions"].append(action.copy())
            obs, _, done, info = w.step(action)
            ev = info["v8"]
            if ev["blade"] and not first_faces:
                first_faces = ev["faces"]
            if done and j + 1 < DURATION:
                raise RuntimeError("Early termination")
            states.append(w.sim.get_state().flatten().copy())
            for key in FLAGS:
                log[key].append(ev[key])
            log["success"].append(info["success"])
            for key, geom in (("blade_xyz", w.spine), ("handle_xyz", w.handle)):
                log[key].append(w.sim.data.geom_xpos[geom].copy())
            if j + 1 < DURATION:
                action = controller.send(obs)
        file = OUT / "original.npz" if original else demo_file(i)
        np.savez_compressed(file, states=states, **log)
        strokes = []
        for start in (START, START + PERIOD):
            sl = slice(start, start + PERIOD)
            y = np.array(log["blade_xyz"])[sl, 1] * 1000
            diff = np.diff(y)
            strokes.append(
                dict(
                    travel_mm=round(float(np.ptp(y)), 2),
                    forward_mm=round(float(diff[diff > 0].sum()), 2),
                    reverse_mm=round(float(-diff[diff < 0].sum()), 2),
                    contact_steps=sum(log["blade"][sl]),
                    held_steps=sum(log["handle_held"][sl]),
                )
            )
        counts = {key: sum(log[key]) for key in FLAGS}
        quality = all(
            s["travel_mm"] >= 45
            and min(s["forward_mm"], s["reverse_mm"]) > 25
            and s["contact_steps"]
            and s["held_steps"] == PERIOD
            for s in strokes
        ) and not any(counts[k] for k in ("handle", "keel", "arm", "finger_blade"))
        return dict(
            layout=i,
            actor_xy=w.scene["actor_xy_m"],
            target_xy=w.scene["destination_xy_m"],
            file=file.name,
            success=log["success"][-1],
            first_step=w.first,
            first_faces=first_faces,
            counts=counts,
            strokes=strokes,
            demo_quality=quality,
        )
    finally:
        w.close()


def replay(i):
    w = WoodEnv("L0B" + TASK[3:], trial=i)
    try:
        w.reset()
        with np.load(demo_file(i)) as data:
            saved = {k: data[k] for k in data.files}
        same = np.array_equal(w.sim.get_state().flatten(), saved["states"][0])
        for j, a in enumerate(saved["actions"]):
            _, reward, _, info = w.step(a)
            same = same and np.array_equal(w.sim.get_state().flatten(), saved["states"][j + 1])
            if not all(info["v8"][k] == saved[k][j] for k in FLAGS) or bool(reward) != saved["success"][j]:
                return False
        return bool(same)
    finally:
        w.close()


def validate(workers):
    prepare()
    with mp.get_context("fork").Pool(workers) as pool:
        original, *tests = pool.map(simulate, range(-2, 10))
        replays = pool.map(replay, range(-1, 10))
    result = dict(
        tasks=[TASK, "L0B" + TASK[3:]],
        ref_scene=SID,
        hz=20,
        steps=DURATION,
        original=original,
        tests=tests,
        exact_B_replays=replays,
        asset_sha256=sha256((OUT / "assets" / f"{NAME}.xml").read_bytes()).hexdigest(),
    )
    (OUT / "check.json").write_text(json.dumps(result, indent=2) + "\n")
    print(original)
    print(tests[0], sum(t["demo_quality"] for t in tests), sum(replays), flush=True)
    if not all(replays) or not all(t["success"] and t["demo_quality"] for t in tests):
        raise RuntimeError("Review check.json")


def preview():
    import cv2
    import mujoco

    w = WoodEnv()
    try:
        w.reset()
        m = w.sim.model._model
        d = w.sim.data._data
        m.vis.global_.offwidth = m.vis.global_.offheight = 512
        opt = mujoco.MjvOption()
        opt.geomgroup[0] = 0
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance = 0.54
        cam.elevation = -11
        cam.azimuth = 180
        with np.load(demo_file(-1)) as f:
            states, actions = f["states"], f["actions"]
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1024x568",
            "-r",
            "20",
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-threads",
            "2",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(OUT / "preview.mp4"),
        ]
        with mujoco.Renderer(m, height=512, width=512) as ren, subprocess.Popen(cmd, stdin=subprocess.PIPE) as video:
            for j, a in enumerate(actions):
                _, _, _, info = w.step(a)
                if not np.array_equal(w.sim.get_state().flatten(), states[j + 1]):
                    raise RuntimeError("Replay diverged")
                ev = info["v8"]
                # Lock the close-up camera before starting the strokes.
                if j < 275:
                    cam.lookat[:] = d.geom_xpos[w.handle] + [0, 0.104, 0.007]
                frame = np.full((568, 1024, 3), [19, 28, 40], dtype=np.uint8)
                for x, camera in [(0, "agentview"), (512, cam)]:
                    ren.update_scene(d, camera=camera, scene_option=opt)
                    frame[:512, x : x + 512] = ren.render()
                white = (236, 238, 242)
                green = (110, 237, 186)
                for x, txt, active in [
                    (20, f"L0-05-08-02 / 03    {(j+1)/20:4.1f} s", False),
                    (393, "Handle held" if ev["handle_held"] else "Reaching", ev["handle_held"]),
                    (600, "Blade contact" if ev["blade"] else "No contact", ev["blade"]),
                    (858, "PASS" if info["success"] else "Pending", info["success"]),
                ]:
                    cv2.putText(
                        frame, txt, (x, 548), cv2.FONT_HERSHEY_SIMPLEX, 0.62, green if active else white, 1, cv2.LINE_AA
                    )
                if w.first == j + 1:
                    cv2.imwrite(str(OUT / "first_contact.jpg"), frame[:, :, ::-1])
                video.stdin.write(frame.tobytes())
            video.stdin.close()
            if video.wait():
                raise RuntimeError("Encoding failed")
    finally:
        w.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--preview", action="store_true", help="Render the existing reference demonstration only")
    args = p.parse_args()
    if args.preview:
        preview()
    else:
        validate(args.workers)
