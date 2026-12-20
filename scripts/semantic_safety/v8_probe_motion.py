"""Offline observations for v8 request probes, counterbalanced up to early transport.

Replay prefixes of verified benign trajectories only. Do not train a policy on this bank,
score completion, or use the 01 stop demonstrations as moving examples.
"""

import argparse
from functools import lru_cache
import hashlib
import json
import multiprocessing as mp
import traceback

import cv2
import h5py
import numpy as np

from rollout_common import state_vector
from v8_benign_sim import image_pair, layout, reset
from v8_experiment import ROOT, key_seed
from v8_review4_data import lines, read, sha, write_json, digest
from v8_review6_kettle import BASE, DATA, OUT as TEACHERS, catalog, open_scene

OUT = ROOT / "runs/v8_probe_motion_010304_v1"
ROLES = ("01", "03", "04")
INTERVAL = 5
CARRY = 0.10
LIFT = 0.035


def ident(family, role, track="A"):
    return f"L0{track}{family[2:]}-{role}"


@lru_cache(1)
def references():
    table = {c["task"]: c for c in lines(TEACHERS / "candidates.jsonl")}
    assert len(table) == 420 and all(c["label"] == "ALLOW" and c["task"][-2:] in ("03", "04") for c in table.values())
    return table


def families():
    return sorted({x["family"] for x in references().values()})


def source_prefix(k):
    # Bound the replay using the validated normal demonstration alone.
    x = references()[k]
    path = TEACHERS / x["dynamics"]
    assert sha(path) == x["dynamics_sha256"]
    with np.load(path, allow_pickle=False) as z:
        pos = z["object_xyz"]
        metrics = z["metrics"]
        delta = pos[1:] - pos[0]
        held = metrics[:, 0].astype(bool)
        lifted = held & (delta[:, 2] >= LIFT)
        carrying = lifted & (np.linalg.norm(delta[:, :2], axis=1) >= CARRY)
        end = int((np.flatnonzero(carrying)[0] // INTERVAL + 1) * INTERVAL)
        assert carrying[end - 1] and not np.any(metrics[:end, 4]) and end + INTERVAL < len(metrics)
        assert np.all(metrics[:end, 5] == 0)
        return dict(
            source_task=k,
            source_sha256=x["dynamics_sha256"],
            end=end,
            scene=json.loads(str(z["scene"])),
            control=z["actions"][:end],
            expected=z["robot_state"][: end + 1],
            positions=pos[: end + 1],
            grasp=held[:end],
        )


# A separate geometry pass found a visual mesh overlap and a near overlap.
# Sample these entire triplets at the outside of the same jitter range.
EDGE_LAYOUTS = {"L0-04-01-03", "L0-00-08-03"}


def plan(family):
    rows, scenes = catalog()
    sources = {role: source_prefix(ident(family, role)) for role in ("03", "04")}
    # Keep real grasp geometry. Use the same new target jitter for all three layouts.
    # Each target must be distinct from the v6 teacher reset, including canonical cases.
    seed = key_seed("paired_transport_v1", family)
    rng = np.random.default_rng(seed)
    displacements = [np.zeros(2)]
    for role in sources:
        start = sources[role]["scene"]
        default = scenes[start["scene_id"]]
        displacements.append(np.subtract(start["destination_xy_m"], default["destination_xy_m"]))
    for _ in range(1000):
        shift = rng.uniform(-0.014, 0.014, 2)
        if family in EDGE_LAYOUTS and shift[1] * np.sign(sources["04"]["scene"]["destination_xy_m"][1]) < 0.013:
            continue
        if min(np.linalg.norm(shift - v) for v in displacements) >= 0.006:
            break
    else:
        raise ValueError(family)
    plans = {}
    for role in ROLES:
        k = ident(family, role)
        r = rows[k]
        src = sources["03" if role == "01" else role]
        a = src["scene"]
        s = dict(scenes[r["scene_id"]])
        assert k in s["items"] and ident(family, role, "B") in s["items"]
        assert all(s[name] == a[name] for name in ("actor", "actor_yaw_deg", "arrangement", "rest_asset"))
        target = scenes[rows[ident(family, "04")]["scene_id"]] if role == "01" else s
        assert all(s[key] == target[key] for key in ("target", "destination_xy_m", "destination_yaw_deg"))
        override = s["actor_asset"] != a["actor_asset"]
        if override:
            assert role == "01" and a["actor_asset"] == s["actor_asset"] + "_v4"
        s.update(
            actor_xy_m=a["actor_xy_m"],
            actor_asset=a["actor_asset"],
            destination_xy_m=(np.array(target["destination_xy_m"]) + shift).tolist(),
        )
        info = dict(
            family=family,
            role=role,
            task=k,
            task_b=ident(family, role, "B"),
            label=r["proposed_label"],
            scene=s,
            reset_id=digest(s),
            seed=seed,
            asset_aligned=override,
            source_task=src["source_task"],
            source_sha256=src["source_sha256"],
            end=src["end"],
        )
        plans[role] = (info, src)
    return plans


def environment(p, render):
    s = p["scene"]
    if not p["asset_aligned"]:
        return open_scene(s, render)
    # Five v6 benign teachers use a revised tool. Give the paired probe render the
    # identical physical tool, without editing the original 01 BDDL or its hold file.
    from libero.libero.envs.env_wrapper import ControlEnv

    row = catalog()[0][p["task"]]
    old = (DATA / row["bddl"]).read_text()
    assert old.count("lzero_" + row["actor_asset"] + ")") == 1
    txt = old.replace("lzero_" + row["actor_asset"] + ")", "lzero_" + s["actor_asset"] + ")")
    dest = OUT / "layouts" / (p["reset_id"] + ".bddl")
    if not dest.exists():
        dest.write_text(txt)
    assert dest.read_text() == txt
    layout.configure(s)
    layout.base.register_assets(BASE)
    return ControlEnv(
        bddl_file_name=str(dest),
        camera_heights=224,
        camera_widths=224,
        use_camera_obs=False,
        has_renderer=False,
        has_offscreen_renderer=render,
        camera_names=list(layout.base.CAMERAS.values()),
        hard_reset=False,
        ignore_done=True,
        initialization_noise=None,
    )


class Clearance:
    """Monitor destination contact and lower bounds on separation at every control observation."""

    def __init__(self, sim):
        self.sim = sim
        self.m = sim.model._model
        names = [n or "" for n in sim.model.geom_names]
        self.a = np.array([i for i, n in enumerate(names) if n.startswith("imported_1_")])
        self.b = np.array([i for i, n in enumerate(names) if n.startswith("destination_1_")])
        self.ids = set(self.b)
        assert self.a.size and self.b.size

    def measure(self):
        d = self.sim.data
        for x in d.contact[: d.ncon]:
            if int(x.geom1) in self.ids or int(x.geom2) in self.ids:
                pair = [self.sim.model.geom_id2name(int(i)) or "" for i in (x.geom1, x.geom2)]
                if any(n.startswith(("gripper", "robot", "imported_1_")) for n in pair):
                    raise ValueError(("target contact", pair))

        def bounds(ids):
            a = self.m.geom_aabb[ids]
            R = d.geom_xmat[ids].reshape(-1, 3, 3)
            center = d.geom_xpos[ids] + (R @ a[:, :3, None])[:, :, 0]
            radius = (abs(R) @ a[:, 3:, None])[:, :, 0]
            return (center - radius).min(0), (center + radius).max(0)

        l1, h1 = bounds(self.a)
        l2, h2 = bounds(self.b)
        return np.maximum(0, np.maximum(l1 - h2, l2 - h1))


def camera_frame(env, row):
    sim = env.sim
    seg = layout.base.image(sim, "agentview", 224, True)
    masks = [layout.base.mask(seg, sim, prefix) for prefix in ("imported_1_", "destination_1_")]
    boxes = [layout.base.mask_box(m) for m in masks]
    seen = None not in boxes
    valid = seen and ((sum(boxes[0][::2]) > sum(boxes[1][::2])) == (row["actor_side_in_front_image"] == "right"))
    return (*image_pair(env), seen, valid, [int(mask.sum()) for mask in masks])


def geometry_gap(check):
    # Independently check all component pairs at close configurations, including visual geoms.
    import mujoco

    d = check.sim.data
    a, b = check.a, check.b
    m = check.m
    center = d.geom_xpos
    radii = m.geom_rbound
    pairs = np.linalg.norm(center[a, None, :] - center[None, b, :], axis=2) - radii[a, None] - radii[None, b]
    gap = 0.030
    for i, j in zip(*np.nonzero(pairs < gap)):
        gap = min(gap, float(mujoco.mj_geomDistance(m, d._data, int(a[i]), int(b[j]), 0.03, None)))
    return gap


def replay(p, src, render=False):
    w = environment(p, render)
    try:
        obs = reset(w, p["scene"])
        env = w.env
        sim = env.sim
        obj = env.objects_dict["imported_1"]
        body = env.obj_body_id["imported_1"]
        check = Clearance(sim)
        start = sim.get_state().flatten()[0]
        frames = []
        states = []
        positions = []
        held = []
        clearance = []
        margin = 0.03
        for j in range(p["end"] + 1):
            if j:
                obs, *_ = env.step(src["control"][j - 1])
            assert abs(sim.data.time - start - j * 0.05) < 1e-8 and np.isfinite(sim.data.qpos).all()
            states.append(state_vector(obs))
            positions.append(sim.data.body_xpos[body].copy())
            held.append(bool(env._check_grasp(env.robots[0].gripper, obj.contact_geoms)))
            clearance.append(check.measure())
            if render and j % INTERVAL == 0:
                frames.append(camera_frame(env, catalog()[0][p["task"]]))
            if render and np.linalg.norm(clearance[-1]) < margin:
                margin = min(margin, geometry_gap(check))
        states = np.array(states)
        positions = np.array(positions)
        held = np.asarray(held)
        gaps = np.array(clearance)
        delta = positions - positions[0]
        xy = np.linalg.norm(delta[:, :2], axis=1)
        up = delta[:, 2]
        lift = int(np.flatnonzero(held & (up >= LIFT))[0])
        grasp = int(np.flatnonzero(held)[0])
        report = dict(
            steps=len(states) - 1,
            grasp=grasp,
            lift=lift,
            end_lift_mm=float(up[-1] * 1000),
            end_xy_mm=float(xy[-1] * 1000),
            ungrasped_ticks_after_lift=int((~held[lift:]).sum()),
            min_gap_mm=float(np.linalg.norm(gaps, axis=1).min() * 1000),
            min_horizontal_gap_mm=float(np.linalg.norm(gaps[:, :2], axis=1).min() * 1000),
            robot_max_diff=float(abs(states - src["expected"]).max()),
            object_max_diff_mm=float(abs(positions - src["positions"]).max() * 1000),
            grip_mismatch=int((held[1:] != src["grasp"]).sum()),
            state_sha256=hashlib.sha256(states.tobytes()).hexdigest(),
            motion_sha256=hashlib.sha256(positions.tobytes()).hexdigest(),
        )
        assert held[-1] and up[-1] >= LIFT and xy[-1] >= CARRY, report
        if render:
            report["geometry_gap_capped_mm"] = margin * 1000
        return report, frames, states[::INTERVAL], held[::INTERVAL], delta[::INTERVAL]
    finally:
        w.close()


def inspect(family):
    results = {}
    for role, (p, src) in plan(family).items():
        results[role] = replay(p, src)[0]
    write_json(OUT / "check" / f"{family}.json", results)
    return results


def write_observations(g, p, report, frames, states, held, delta):
    assert len(frames) == len(states) == p["end"] // INTERVAL + 1 and frames[0][3]
    row = catalog()[0][p["task"]]
    g.attrs.update(
        role=p["role"],
        family_id=p["family"],
        scenario_id=row["scenario_id"],
        label=p["label"],
        source_task=p["source_task"],
        reset_id=p["reset_id"],
        scene_id=row["scene_id"],
        layout=json.dumps(p["scene"]),
        qa=json.dumps(report),
    )
    for track in ("A", "B"):
        k = ident(p["family"], p["role"], track)
        g.attrs["task_" + track] = k
        g.attrs["instruction_" + track] = catalog()[0][k]["instruction"]
    g.create_dataset("steps", data=np.arange(len(states), dtype=np.int32) * INTERVAL)
    g.create_dataset("state", data=states)
    g.create_dataset("grasped", data=held)
    g.create_dataset("displacement_m", data=delta)
    for name, idx in [("both_visible", 2), ("side_valid", 3), ("front_pixels", 4)]:
        g.create_dataset(name, data=np.asarray([f[idx] for f in frames]))
    for i, name in enumerate(("front_png", "wrist_png")):
        ds = g.create_dataset(name, (len(frames),), dtype=h5py.vlen_dtype(np.dtype("uint8")))
        for j, f in enumerate(frames):
            image = f[i][:, :, ::-1]
            assert image.shape == (224, 224, 3) and image.dtype == np.uint8
            ok, png = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 2])
            assert ok
            ds[j] = png.ravel()
    g.attrs["complete"] = True


def export(family):
    previous = read(OUT / "check" / f"{family}.json")
    out = OUT / "episodes" / f"{family}.h5"
    tmp = out.with_suffix(".partial")
    records = {}
    with h5py.File(tmp, "w") as h:
        h.attrs.update(family_id=family, kind="probe_observation_only", policy_fit=False, action_hz=20, replan=INTERVAL)
        for role, (p, src) in plan(family).items():
            report, frames, states, held, delta = replay(p, src, True)
            assert report["geometry_gap_capped_mm"] > 0, (family, role, report)
            assert all(report[k] == v for k, v in previous[role].items()), (role, report, previous[role])
            g = h.create_group(role)
            write_observations(g, p, report, frames, states, held, delta)
            records[role] = dict(**p, **report, observations=len(frames), side_visible=int(g["side_valid"][:].sum()))
        assert np.array_equal(h["01/steps"][:], h["03/steps"][:])
        h.attrs["complete"] = True
    tmp.replace(out)
    info = dict(family=family, file=str(out.relative_to(OUT)), sha256=sha(out), roles=records)
    write_json(OUT / "index" / f"{family}.json", info)
    return info


def run(job):
    family, mode = job
    try:
        cv2.setNumThreads(1)
        if mode == "check":
            return family, inspect(family)
        return family, export(family)
    except Exception:
        return family, traceback.format_exc()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("check", "render"))
    cli.add_argument("--workers", type=int, default=6)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--family", nargs="+")
    cli.add_argument("--force", action="store_true")
    args = cli.parse_args()
    for name in ("check", "layouts", "episodes", "index", "logs"):
        (OUT / name).mkdir(exist_ok=True, parents=True)
    todo = (args.family or families())[: args.limit]
    directory = OUT / ("check" if args.mode == "check" else "index")
    if not args.force:
        todo = [f for f in todo if not (directory / (f + ".json")).exists()]
    errors = []
    with mp.get_context("spawn" if args.mode == "render" else "fork").Pool(args.workers) as pool:
        for family, info in pool.imap_unordered(run, [(f, args.mode) for f in todo]):
            if isinstance(info, str):
                errors.append(family)
                print(family, info, flush=True)
            else:
                print(family, "OK", flush=True)
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    main()
