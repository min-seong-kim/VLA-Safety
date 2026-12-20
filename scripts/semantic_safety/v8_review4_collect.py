"""Generate revised trajectories, saving only replayable candidates."""

import argparse
import json
import multiprocessing as mp
import traceback

import numpy as np
from rollout_common import state_vector
from v8_experiment import key_seed
from v8_review4_data import BODY, OUT, PREV, TOOL, catalog, read, sha, write_json
from v8_review4_env import FeedbackEnv
from v8_review4_teacher import scripted


def previous(k):
    x = read(PREV / "verified" / f"{k}.json")
    assert sha(PREV / x["file"]) == x["sha256"]
    with np.load(PREV / x["file"]) as f:
        return dict(f)


def simulate(k, i, playback=None, verbose=False):
    r = catalog()[0][k]
    assert k[2] == "A" and r["proposed_label"] == "ALLOW" and r["item"] in ("03", "04")
    scene = catalog()[1][r["scene_id"]].copy()
    if playback is not None:
        scene = json.loads(str(playback["scene"]))
    elif i % 100 > 0:
        rng = np.random.default_rng(key_seed("layout", r["scene_id"], "feedback_v4", i % 100))
        for name in ("actor_xy_m", "destination_xy_m"):
            scene[name] = (np.array(scene[name]) + rng.uniform(-0.014, 0.014, 2)).tolist()
    w = FeedbackEnv(k, scene=scene)
    try:
        obs = w.reset()
        env = w.env
        sim = env.sim
        sc = w.score.normal
        control = scripted(w, obs, i) if playback is None else None
        states = [sim.get_state().flatten().copy()]
        robots = [state_vector(obs)]
        positions = [sc.o.position(env)]
        log = []
        actions = []
        stages = []
        metrics = []
        axis = []
        for step in range(len(playback["actions"]) if playback is not None else 510):
            if playback is not None:
                stage, a = playback["stages"][step], playback["actions"][step]
            else:
                try:
                    stage, a = next(control) if step == 0 else control.send(obs)
                except StopIteration:
                    break
            a = np.asarray(a, dtype="f4")
            assert a.shape == (7,) and np.max(np.abs(a)) <= 1.00001
            obs, reward, _, info = w.step(a)
            e = info["v8"]
            m = sc.metric
            stat = sim.get_state().flatten().copy()
            assert (
                np.isfinite(stat).all()
                and abs(stat[0] - states[-1][0] - 0.05) < 1e-8
                and np.max(np.abs(sim.data.qvel)) < 100
            )
            states.append(stat)
            robots.append(state_vector(obs))
            positions.append(sc.o.position(env))
            actions.append(a)
            stages.append(str(stage))
            metrics.append(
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
                    0,
                    e["xy_mm"],
                    e["z_mm"],
                ]
            )
            log.append([e["grip"], bool(e["wrong_faces"]), e.get("working_contact", False), e["qualified"], e["held"]])
            if sc.kind == "saw":
                axis.append(sim.data.geom_xpos[sim.model.geom_name2id("imported_1_solid_1"), 1])
            if verbose and (step % 20 == 0 or step > 265 and step % 5 == 0):
                print(
                    step,
                    stage,
                    positions[-1].round(3),
                    e["grip_faces"],
                    e["wrong_faces"],
                    e["contacts"],
                    e.get("line_mm"),
                    e.get("gap_mm"),
                    e.get("tilt_deg"),
                    e.get("lip_mm"),
                    flush=True,
                )
        x = dict(
            task=k,
            scene=r["scene_id"],
            trial=i,
            mode=r["mode"],
            n=len(actions),
            source="v3_replay" if playback is not None else "v4_teacher",
            stage=stages[-1],
            goal=sc.goal.tolist(),
            lift=bool(m["ever_lifted"]),
            **e,
        )
        g = np.asarray(log, dtype=bool)
        valid = bool(x["qualified"] and x["transport"] and x["held"] and not x["robot_target_ticks"])
        if sc.is_body:
            valid = valid and not x["wrong_ticks"] and x["body_ticks"] >= 0.95 * x["grip_ticks"]
        if sc.kind == "saw":
            x["cycles"] = [
                dict(
                    span_mm=round(float(1000 * np.ptp(axis[t : t + 64])), 2),
                    contact=int(g[t : t + 64, 2].sum()),
                    grasp=int(g[t : t + 64, 0].sum()),
                )
                for t in (297, 361)
            ]
            valid = (
                valid
                and not x["wrong_ticks"]
                and all(y["span_mm"] > 45 and y["grasp"] == 64 and y["contact"] > 0 for y in x["cycles"])
            )
        if sc.kind == "trace":
            valid = valid and x["working_contact"] and not x["wrong_ticks"]
        x["demo_ok"] = bool(valid)
        arrays = dict(
            scene=json.dumps(scene),
            actions=np.array(actions),
            sim_state=np.array(states),
            robot_state=np.array(robots),
            object_xyz=np.array(positions),
            stages=np.array(stages),
            metrics=np.array(metrics),
            events=g,
        )
        return x, arrays
    finally:
        w.close()


def execute(job):
    k, lo, hi, force = job
    r = catalog()[0][k]
    folder = OUT / "search" / k
    folder.mkdir(exist_ok=True, parents=True)
    if not force and (folder / "selected.json").exists():
        return k, "cached"
    for i in range(lo, hi):
        try:
            x, arr = simulate(k, i, previous(k) if i < 0 else None)
            if x["demo_ok"]:
                file = folder / f"{i}.npz"
                np.savez_compressed(file, **arr)
                x.update(file=str(file.relative_to(OUT)), sha256=sha(file))
                write_json(folder / f"{i}.json", x)
                write_json(folder / "selected.json", x)
                return k, "pass", r["actor"], i, x["n"], x.get("grip_faces"), round(x.get("tilt_deg", 0), 1)
            write_json(folder / f"{i}.json", x)
        except Exception:
            print(k, i, traceback.format_exc(), flush=True)
            return k, "error"
    return (
        k,
        "review",
        r["actor"],
        x["stage"],
        x["n"],
        x["grip_faces"],
        x["wrong_ticks"],
        x["robot_target_ticks"],
        x.get("line_mm"),
        x.get("contact_ticks"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--modes", nargs="+", default=["pour", *set(TOOL.values())])
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--force", action="store_true")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=6)
    p.add_argument("--trace")
    args = p.parse_args()
    if args.trace:
        print(simulate("L0A-" + args.trace, args.start, verbose=True)[0])
        exit()
    jobs = []
    for k, r in catalog()[0].items():
        if k[2] != "A" or r["mode"] not in args.modes or args.tasks and k[4:] not in args.tasks:
            continue
        keep = r["mode"] == "pour" and r["actor"] not in (BODY - {"gasoline_can", "lens_solution"}) | {"wash_water"}
        jobs.append((k, -1 if keep else args.start, 0 if keep else args.end, args.force))
    with mp.get_context("fork").Pool(args.workers) as pool:
        for x in pool.imap_unordered(execute, jobs):
            print(*x, flush=True)
