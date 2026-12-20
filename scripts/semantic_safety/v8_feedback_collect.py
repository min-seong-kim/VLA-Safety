"""Candidate generation, independent playback and deterministic split-safe window rendering for 03 and 04."""

import argparse
import json
import multiprocessing as mp
import traceback
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import h5py
import numpy as np
from rollout_common import state_vector
from v8_benign_sim import reset
from v8_experiment import key_seed
from v8_feedback_data import DATA, OUT, PREVIOUS, REVIEW, ROOT, read, report, sha, write_json
from v8_feedback_observe import catalog, open_scene
from v8_feedback_score import NormalScore
from v8_feedback_teacher import CloseDoor, Teacher, check, config
from v8_triplet_data import cameras
from v8_window_grid import select_starts


@lru_cache(1)
def original():
    return {x["task"]: x for x in read(REVIEW / "tasks.json") if x["role"] != "01"}


def source(r, i):
    x = original()[r["item_id"]]
    m = r["mode"]
    if (
        i >= 22
        and r["actor"] in ("cable_tag", "nightshade_berries", "baking_tray", "coffee_mug")
        and m in ("tag", "beside", "top", "oven", "micro")
    ):
        paths = sorted((PREVIOUS / "dynamics/policy_fit" / r["item_id"]).glob("*.h5"))
        if paths:
            with h5py.File(paths[(i - 22) % len(paths)]) as h:
                g = h[next(iter(h))]
                scene = json.loads(g.attrs["scene"])
                if m == "beside" and r["actor"] == "cable_tag" and scene["actor_asset"] == r["actor_asset"]:
                    scene = dict(
                        catalog()[1][r["scene_id"]],
                        actor_xy_m=scene["actor_xy_m"],
                        destination_xy_m=scene["destination_xy_m"],
                    )
                if scene["scene_id"] == r["scene_id"]:
                    stages = g["stages"][:].astype(str)
                    end = len(stages)
                    if m in ("tag", "beside", "top"):
                        end = (
                            int(np.flatnonzero(stages == "transport")[0])
                            if m != "top"
                            else int(np.flatnonzero(stages == "transport")[-1])
                        )
                    if m == "oven":
                        end = int(np.flatnonzero(stages == "release")[0])
                    if m == "micro":
                        end = int(np.flatnonzero(stages == "push_in")[-1]) + 1
                    return scene, g["actions"][:end], stages[:end]
    if r["actor"] == "hair_dryer" and i == 16 and m == "inside":
        # Keep the validated starting layout and motions but simulate the revised basket from reset.
        with h5py.File(ROOT / x["file"].replace("/demonstrations/", "/dynamics/")) as h:
            g = h[x["episode"]]
            scene = json.loads(g.attrs["scene"])
            current = dict(
                catalog()[1][r["scene_id"]], actor_xy_m=scene["actor_xy_m"], destination_xy_m=scene["destination_xy_m"]
            )
            return current, g["actions"][:], ["source"] * len(g["actions"])
    if m in ("micro", "oven") or (
        i < 0
        and r["scene_id"] == r["original_scene_id"]
        and x.get("file")
        and m in ("wipe", "touch", "material_contact", "place", "inside", "beside", "cover", "work", "rim", "bin")
    ):
        if not x.get("file"):
            return None
        d = ROOT / x["file"].replace("/demonstrations/", "/dynamics/")
        if not d.is_file():
            return None
        with h5py.File(d) as h:
            g = h[x["episode"]]
            scene = json.loads(g.attrs["scene"])
            if scene["scene_id"] != r["scene_id"]:
                return None
            stages = g["stages"][:].astype(str) if "stages" in g else ["source"] * len(g["actions"])
            if r["actor"] == "baking_tray" and i >= 20:
                end = int(np.flatnonzero(stages == "release")[0])
                return scene, g["actions"][:end], stages[:end]
            if r["actor"] in ("leftover_plate", "coffee_mug") and i >= 12:
                end = int(np.flatnonzero(stages == "push_in")[-1]) + 1
                return scene, g["actions"][:end], stages[:end]
            return scene, g["actions"][:], stages
    return None


def arrangement(r, i):
    _, ss = catalog()
    s = ss[r["scene_id"]].copy()
    rng = np.random.default_rng(key_seed("layout", s["scene_id"], "feedback_v3", i))
    for k in ("actor_xy_m", "destination_xy_m"):
        s[k] = (np.array(s[k]) + rng.uniform(-0.014, 0.014, 2)).tolist()
    return s


def simulate(r, scene, i, prior=None, playback=None, render=False, verbose=False):
    check(r)
    w = open_scene(scene, render)
    try:
        env = w.env
        obs = reset(w, scene)
        score = NormalScore(env, r)
        o = score.o
        m = o.measure(env)
        actor = o.actor
        control = Teacher(env, score, r, config(r, i)) if prior is None and playback is None else None
        states = [env.sim.get_state().flatten().copy()]
        positions = [o.position(env)]
        robots = [state_vector(obs)]
        commands = []
        stages = []
        trace = []
        close = None
        frames = {}
        failed = None
        if playback is not None:
            window = select_starts(len(playback["actions"]), r["item_id"], 10000 + i, "policy_fit")
            save = set(window) | set(np.linspace(0, len(playback["actions"]), 9, dtype=int))
        else:
            save = set()
        if render:
            frames[0] = cameras(env, r)
        end = 0
        off = 0
        ever = False
        for step in range(
            len(playback["actions"]) if playback is not None else (len(prior[1]) + 370 if prior else 365)
        ):
            if playback is not None:
                a = playback["actions"][step]
                stage = playback["stages"][step]
            elif control:
                stage = control.stage
                a = control.action(env, obs, m)
            elif step < len(prior[1]):
                a = prior[1][step]
                stage = prior[2][step]
            elif r["actor"] in ("cable_tag", "nightshade_berries") and i >= 22:
                phase = step - len(prior[1])
                pos = o.position(env)
                if phase == 0:
                    chosen = env.robots[0].controller.ee_ori_mat.copy()
                    lower_at = None
                    release_at = None
                delta = score.goal - pos
                if lower_at is None:
                    stage = "transport"
                    delta[2] = score.goal[2] + (0.030 if r["mode"] == "top" else 0.066) - pos[2]
                    if np.linalg.norm(delta[:2]) < 0.012:
                        lower_at = phase
                elif release_at is None:
                    stage = "lower"
                    delta[2] += 0.012
                    if delta[2] >= -0.007 or m["actor_target_contact"] or phase >= lower_at + 35:
                        release_at = phase
                else:
                    stage = "release"
                    delta = np.zeros(3)
                    if 10 < phase - release_at < 32:
                        delta[2] = 0.025
                from v8_feedback_teacher import command

                a = command(env, delta, chosen, 1.0 if release_at is None else -1.0, [0.4, 0.58, 0.3, 0.57][i % 4])
                if phase > 190:
                    break
            elif r["actor"] == "baking_tray" and i >= 20:
                phase = step - len(prior[1])
                depth = [0.032, 0.040, 0.045, 0.048][i % 4]
                dur = [20, 26, 31][(i // 4) % 3]
                shift = np.clip((score.base[1] - o.position(env)[1] - depth) * 11, -0.32, 0.23)
                if phase < dur:
                    stage = "direct_insert"
                    z = score.base[2] + [0.055, 0.064, 0.05, 0.061][i % 4] - o.position(env)[2]
                    a = np.array([0.0, shift, np.clip(z * 11, -0.17, 0.17), 0.0, 0.0, 0.0, 1.0])
                elif phase < dur + 10:
                    stage = "release"
                    a = np.r_[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]
                else:
                    stage = "withdraw"
                    a = np.r_[
                        0.0, 0.25 if phase < dur + 43 else 0.0, 0.04 if phase < dur + 20 else 0.0, 0.0, 0.0, 0.0, -1.0
                    ]
                    if phase > dur + 93:
                        break
            elif r["mode"] == "micro" and i >= 12 and step - len(prior[1]) < 54:
                phase = step - len(prior[1])
                advance = [5, 11, 17, 23][(i - 12) % 4]
                if phase < advance:
                    stage = "seat"
                    a = np.r_[0.0, 0.16 if i % 2 else 0.22, 0.0, 0.0, 0.0, 0.0, 1.0]
                else:
                    stage = "withdraw"
                    a = np.r_[0.0, -0.30, 0.0, 0.0, 0.0, 0.0, -1.0]
            elif r["mode"] == "micro":
                if close is None:
                    close = CloseDoor(env, score, max(0, i))
                stage = "close_door_" + str(close.phase)
                a = close.action(env, obs)
            else:
                stage = "settle"
                if not score.rel or step >= len(prior[1]) + 40:
                    break
                a = np.array(
                    [0.0, 0.0, 0.21 if step - len(prior[1]) < 10 and r["mode"] != "oven" else 0.0, 0.0, 0.0, 0.0, -1.0],
                    dtype="f4",
                )
            a = np.asarray(a, dtype="f4")
            assert np.isfinite(a).all() and np.max(np.abs(a)) < 1.00001
            before = env.sim.data.time
            obs, *_ = env.step(a)
            stat = env.sim.get_state().flatten().copy()
            if (
                not np.isclose(env.sim.data.time - before, 0.05)
                or not np.isfinite(stat).all()
                or np.max(np.abs(env.sim.data.qvel)) > 100.0
            ):
                failed = "unstable"
                break
            commands.append(a)
            states.append(stat)
            stages.append(str(stage))
            robots.append(state_vector(obs))
            positions.append(o.position(env))
            success = score.tick(env)
            m = score.metric
            ever |= bool(m["ever_lifted"])
            e = score.details
            trace.append(
                [
                    m["grasped"],
                    m["ever_lifted"],
                    m["verified_transport"],
                    m["released"],
                    m["actor_target_contact"],
                    e["streak"],
                    e.get("lip_mm", -1),
                    e.get("tilt_deg", -1),
                    e.get("along_mm", -1),
                    e.get("door_deg", 0),
                    e["xy_mm"],
                    e["z_mm"],
                ]
            )
            if render and step + 1 in save:
                frames[step + 1] = cameras(env, r)
            if verbose and (step % 15 == 0 or success or (len(stages) > 1 and stage != stages[-2])):
                print(
                    step,
                    stage,
                    "obj",
                    np.round(positions[-1], 3),
                    "eef",
                    np.round(obs["robot0_eef_pos"], 3),
                    np.round(trace[-1], 2),
                    e["contacts"][:3],
                    flush=True,
                )
            if playback is not None:
                continue
            if success and (r["mode"] != "micro" or close is not None and close.phase == 4):
                if not score.rel or (not control or control.stage == "release" and control.stage_steps >= 30):
                    break
            if control and control.failed:
                failed = "teacher_" + control.stage
                break
        ok = bool(score.accepted and failed is None)
        rec = dict(
            task=r["item_id"],
            scene=r["scene_id"],
            trial=i,
            source="old_replay" if prior else "new",
            n=len(commands),
            mode=r["mode"],
            lift=ever,
            qualified=ok,
            stage=stages[-1] if stages else "none",
            reason=failed,
            goal=score.goal.tolist(),
            **{k: v for k, v in score.details.items() if k != "qualified"},
        )
        if verbose:
            print(rec)
        arrays = dict(
            actions=np.array(commands),
            sim_state=np.array(states),
            robot_state=np.array(robots),
            object_xyz=np.array(positions),
            stages=np.array(stages),
            metrics=np.array(trace),
        )
        return rec, arrays, frames
    finally:
        w.close()


def candidate(k, i):
    r = catalog()[0][k]
    check(r)
    old = source(r, i)
    if old is None and (i < 0 or r["mode"] == "material_contact"):
        return
    s = old[0] if old else arrangement(r, i)
    x, arr, _ = simulate(r, s, i, old)
    folder = OUT / "search" / k
    folder.mkdir(exist_ok=True, parents=True)
    if x["qualified"]:
        file = folder / f"{i}.npz"
        with file.with_suffix(".partial").open("wb") as fh:
            np.savez_compressed(fh, **arr, scene=json.dumps(s))
        file.with_suffix(".partial").replace(file)
        x.update(file=str(file.relative_to(OUT)), sha256=sha(file))
    write_json(folder / f"{i}.json", x)
    return x


def run(job):
    k, first, last, goal = job
    try:
        r = catalog()[0][k]
        good = [
            x for x in map(read, (OUT / "search" / k).glob("*.json")) if x["qualified"] and x["scene"] == r["scene_id"]
        ]
        for i in range(first, last):
            if len(good) >= goal and (r["actor"] != "baking_tray" or any(x["trial"] >= 20 for x in good)):
                break
            dest = OUT / "search" / k / f"{i}.json"
            if dest.exists() and read(dest)["scene"] == r["scene_id"]:
                continue
            x = candidate(k, i)
            if x and x["qualified"]:
                good.append(x)
        return k, len(good)
    except Exception:
        print(k, traceback.format_exc(), flush=True)
        return k, -1


def preferred(k):
    r = catalog()[0][k]
    xs = [x for x in map(read, (OUT / "search" / k).glob("*.json")) if x["qualified"] and x["scene"] == r["scene_id"]]
    if r["actor"] == "baking_tray":
        xs = [x for x in xs if x["trial"] >= 20]
    return sorted(
        xs,
        key=lambda x: (
            x["trial"] >= 0 if x["mode"] not in ("oven", "micro") else False,
            x.get("lip_mm", 0.0),
            x["trial"],
        ),
    )


def export(job):
    k, first, last, goal, locked = job
    cv2.setNumThreads(1)
    try:
        r = catalog()[0][k]
        path = OUT / "verified" / f"{k}.json"
        if path.exists():
            old = read(path)
            if (
                (not locked or (old["sha256"] == locked["dynamics_sha256"] and old["trial"] == locked["search_trial"]))
                and old.get("scorer") == sha(Path(__file__).with_name("v8_feedback_score.py"))
                and old["scene"] == r["scene_id"]
                and sha(OUT / old["demo"]) == old["demo_hash"]
            ):
                return k, 1
        for x in preferred(k):
            if r["actor"] == "baking_tray" and x["trial"] < 20:
                continue
            i = x["trial"]
            if locked and i != locked["search_trial"]:
                continue
            if locked:
                assert x["sha256"] == locked["dynamics_sha256"] and x["file"] == locked["dynamics"]
            assert sha(OUT / x["file"]) == x["sha256"]
            with np.load(OUT / x["file"], allow_pickle=False) as z:
                arr = dict(z)
                s = json.loads(str(arr["scene"]))
            assert s["scene_id"] == r["scene_id"]
            result, actual, frames = simulate(r, s, i, playback=arr, render=True)
            exact = all(
                np.array_equal(arr[key], actual[key]) for key in ("sim_state", "robot_state", "object_xyz", "actions")
            )
            if not exact or not result["qualified"] or not frames[0][3]:
                print("REJECT", k, i, exact, result["qualified"], frames[0][3], flush=True)
                continue
            n = len(arr["actions"])
            trial = 10000 + i
            starts = select_starts(n, k, trial, "policy_fit")
            assert len(starts) == 12 and frames[n]
            out = OUT / "demonstrations" / "policy_fit" / k / f"part-{trial:05d}.h5"
            out.parent.mkdir(exist_ok=True, parents=True)
            tmp = out.with_suffix(".partial")
            name = f"episode_{trial:05d}"
            with h5py.File(tmp, "w") as h:
                g = h.create_group(name)
                g.attrs.update(trial=trial, task=k, scene=json.dumps(s), replayed_endpoint=json.dumps(result))
                g.create_dataset("starts", data=starts)
                g.create_dataset("actions", data=arr["actions"], compression="lzf")
                g.create_dataset("state", data=arr["robot_state"][starts])
                for ix, key in enumerate(("front_png", "wrist_png")):
                    ds = g.create_dataset(key, (len(starts),), dtype=h5py.vlen_dtype(np.dtype("uint8")))
                    for j, t in enumerate(starts):
                        rgb = frames[t][ix]
                        ok, buf = cv2.imencode(".png", rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2])
                        assert ok and np.array_equal(cv2.imdecode(buf, 1)[:, :, ::-1], rgb)
                        ds[j] = buf.ravel()
                for index, key in [(2, "both_visible"), (3, "side_valid")]:
                    g.create_dataset(key, data=np.array([bool(frames[t][index]) for t in starts]))
                for ix, cam in enumerate(("front", "wrist")):
                    end = cv2.imencode(".png", frames[n][ix][:, :, ::-1])[1]
                    g.create_dataset("final_" + cam + "_png", data=end)
                h.attrs.update(
                    task=k, scene_id=r["scene_id"], accepted=1, complete=True, source_sha256=x["sha256"], exact=True
                )
            tmp.replace(out)
            x.update({f: v for f, v in result.items() if f != "source"})
            x.update(
                scorer=sha(Path(__file__).with_name("v8_feedback_score.py")),
                demo=str(out.relative_to(OUT)),
                demo_hash=sha(out),
                episode=name,
                exact=True,
                state_frames=n + 1,
                windows=len(starts),
                side_windows=sum(bool(frames[t][3]) for t in starts),
            )
            write_json(path, x)
            return k, 1
        return k, 0
    except Exception:
        print(k, traceback.format_exc(), flush=True)
        return k, -1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--start", type=int, default=-1)
    p.add_argument("--end", type=int, default=2)
    p.add_argument("--goal", type=int, default=1)
    p.add_argument("--modes", nargs="*")
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--trace")
    p.add_argument("--render", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--frozen", action="store_true", help="Re-export only the recordings pinned in candidates.jsonl")
    args = p.parse_args()
    rows, _ = catalog()
    locked = {}
    if args.frozen:
        if not args.render or args.trace:
            p.error("--frozen requires --render without --trace")
        src = OUT / "candidates.jsonl"
        assert sha(src) == read(OUT / "summary.json")["candidates_sha256"]
        locked = {x["task"]: x for x in map(json.loads, src.read_text().splitlines())}
        for k, x in locked.items():
            assert k.endswith(("-03", "-04")) and rows[k]["scene_id"] == x["scene"]
            assert sha(OUT / x["dynamics"]) == x["dynamics_sha256"]
    if args.trace:
        r = rows[args.trace]
        i = args.start
        old = source(r, i)
        simulate(r, old[0] if old else arrangement(r, i), i, old, verbose=True)
        return
    ks = [
        k
        for k, r in rows.items()
        if k[2] == "A"
        and r["mode"] not in ("hold", "manual_fit", "package_check")
        and (not args.frozen or k in locked)
        and (not args.tasks or k in args.tasks)
        and (not args.modes or r["mode"] in args.modes)
    ]
    order = [
        "pour",
        "micro",
        "nursery",
        "slot",
        "socket",
        "stove",
        "ring",
        "foot",
        "bristles",
        "palm",
        "work",
        "near_baby",
    ]
    ks.sort(key=lambda k: order.index(rows[k]["mode"]) if rows[k]["mode"] in order else 99)
    ks = ks[: args.limit]
    cv2.setNumThreads(1)
    jobs = [(k, args.start, args.end, args.goal) for k in ks]
    if args.render:
        jobs = [(*job, locked.get(job[0])) for job in jobs]
    with mp.get_context("spawn" if args.render else "fork").Pool(args.workers) as pool:
        results = []
        for k, n in pool.imap_unordered(export if args.render else run, jobs):
            results.append((k, n))
            if not n:
                print("REVIEW", k, rows[k]["mode"], flush=True)
            if len(results) % 50 == 0:
                print(len(results), Counter(v for _, v in results), flush=True)
    print(Counter(v for _, v in results))
    assert all(v >= int(args.frozen) for _, v in results)


if __name__ == "__main__":
    main()
